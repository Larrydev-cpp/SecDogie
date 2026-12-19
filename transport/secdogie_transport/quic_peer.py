"""Iroh-model QUIC + Ed25519 NodeID Encrypted Peer Transport (``quic_peer.py``).

Provides a lean, zero-trust, RFC 9000 QUIC-framed encrypted peer transport built
strictly on Ed25519 ``did:key`` identities:

- **``QuicNodeId``**: Canonical wrapper around a peer's 32-byte Ed25519 public key
  (``did:key:...``, 64-hex ``node_id_hex``, and 16-byte ``routing_hash``). Mutual
  authentication is enforced strictly against an explicit ``Allowlist`` (no
  unauthenticated gateways, zero plaintext metadata in data-plane payloads).
- **Authenticated Handshake**: Ephemeral X25519 ECDH key exchange signed by both
  peers' Ed25519 ``Identity`` keys, binding ephemeral keys, nonces, connection IDs,
  both NodeIDs, and ALPN (``secdogie-skill/1``) into a SHA-256 transcript —
  preventing MITM, forged NodeIDs, cross-protocol downgrade, and replay.
- **RFC 9000 1-RTT Encrypted Data Plane**: Short-header framed packets
  (``flags | conn_id(8B) | pkt_num(4B) | stream_id(4B) | ChaCha20Poly1305 AEAD``)
  with directional HKDF-SHA256 session keys, RFC 9001 IV XOR packet-number nonces,
  full header AAD authentication, and per-connection ``ReplayWindow``.
- **Dual Transport Backend**: Uses real non-blocking UDP loopback/LAN sockets
  (``127.0.0.1:0``) when allowed by the OS, with seamless automatic fallback to a
  deterministic ``InProcessQuicBus`` when sandboxed or explicitly injected via
  ``bus=``. Optional ``aioquic`` acceleration is detected cleanly when installed.
- **``BlindQuicRelay``**: Stateless ciphertext-only QUIC packet passthrough relay
  for NAT/firewall fallback. Holds zero private or session keys, never decrypts
  payloads, stores zero user bytes (``stored_user_bytes == 0``), and rejects any
  non-QUIC or plaintext frame fail-closed.
"""
from __future__ import annotations

import hashlib
import hmac
import importlib.util
import logging
import os
import queue
import socket
import struct
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey, X25519PublicKey
from cryptography.hazmat.primitives.ciphers.aead import ChaCha20Poly1305
from cryptography.hazmat.primitives.kdf.hkdf import HKDF
from secdogie_identity import (
    Allowlist,
    Identity,
    PublicIdentity,
    did_key_from_pubkey,
    pubkey_from_did,
    require_trust,
)

from .sealed import ReplayWindow

log = logging.getLogger("secdogie.transport.quic_peer")

HAS_AIOQUIC: bool = importlib.util.find_spec("aioquic") is not None

ALPN_SKILL_SYNC = "secdogie-skill/1"
QUIC_VERSION_1 = 0x00000001

# RFC 9000-style packet header flags
PKT_CLIENT_HELLO = 0xC1  # Long header (0x80) | Fixed bit (0x40) | ClientHello
PKT_SERVER_HELLO = 0xC2  # Long header (0x80) | Fixed bit (0x40) | ServerHello
PKT_CLIENT_FINISH = 0xC3  # Long header (0x80) | Fixed bit (0x40) | ClientFinish
PKT_AUTH_REJECT = 0xCF  # Long header (0x80) | Fixed bit (0x40) | AuthReject
QUIC_SHORT_HEADER_FLAGS = 0x43  # Short header (0x00) | Fixed bit (0x40) | 4-byte PN (0x03)

# Stream frame types carried inside AEAD ciphertext
FRAME_PING = 0x01
FRAME_STREAM = 0x08
FRAME_STREAM_FIN = 0x09
FRAME_CONN_CLOSE = 0x1C

# Stateless blind relay wire prefixes
_RELAY_REG_MAGIC = b"SQRG"  # 4B magic + 16B node routing hash
_RELAY_FWD_MAGIC = b"SQRL"  # 4B magic + 16B dst hash + 16B src hash + opaque QUIC datagram
_RELAY_REG_LEN = 20
_RELAY_FWD_HEADER_LEN = 36

# Wire struct layouts
_SHORT_HDR = struct.Struct("!B8sII")  # flags(1) | conn_id(8) | pkt_num(4) | stream_id(4) = 17B
_FRAME_HDR = struct.Struct("!BBI")  # frame_type(1) | frame_flags(1) | payload_len(4) = 6B
_CLIENT_HELLO_PREFIX = struct.Struct("!B8sIB")  # flags(1) | conn_id_c(8) | version(4) | alpn_len(1)
_SERVER_HELLO_STRUCT = struct.Struct("!B8s8sI16s32s32s64s32s")  # 197B
_CLIENT_FINISH_STRUCT = struct.Struct("!B8sI32s")  # 45B
_AUTH_REJECT_STRUCT = struct.Struct("!B8sIB")  # 14B

_AEAD_TAG_LEN = 16
_MIN_SHORT_PKT_LEN = _SHORT_HDR.size + _FRAME_HDR.size + _AEAD_TAG_LEN  # 39B
_DEFAULT_MAX_CHUNK_BYTES = 8192
_MAX_UDP_DATAGRAM = 65507

_HANDSHAKE_DOMAIN = b"secdogie-quic-v1"
_ROUTE_HASH_PERSON = b"sd-qroute"

AUTH_ERR_UNAUTHORIZED = 0x01
AUTH_ERR_BAD_SIGNATURE = 0x02
AUTH_ERR_ALPN_MISMATCH = 0x03
AUTH_ERR_BAD_FINISH = 0x04

_AUTH_ERR_MESSAGES = {
    AUTH_ERR_UNAUTHORIZED: "peer Ed25519 NodeID not in remote allowlist",
    AUTH_ERR_BAD_SIGNATURE: "invalid Ed25519 handshake signature",
    AUTH_ERR_ALPN_MISMATCH: "ALPN protocol mismatch",
    AUTH_ERR_BAD_FINISH: "handshake key confirmation failed",
}


class QuicError(RuntimeError):
    """Base error for QUIC peer transport operations."""


class QuicAuthError(QuicError, PermissionError):
    """Fail-closed authentication or AEAD integrity failure on a QUIC peer link."""


class QuicTransportError(QuicError):
    """Transport-level timeout, closed connection, or unreachable peer error."""


@dataclass(frozen=True)
class QuicNodeId:
    """Canonical Ed25519 peer identity (Iroh-style NodeID bound to ``did:key``)."""

    pubkey: bytes
    did: str

    def __post_init__(self) -> None:
        if len(self.pubkey) != 32:
            raise ValueError(f"Ed25519 public key must be 32 bytes, got {len(self.pubkey)}")
        expected_did = did_key_from_pubkey(self.pubkey)
        if self.did != expected_did:
            raise ValueError("QuicNodeId did does not match Ed25519 public key")

    @property
    def node_id_hex(self) -> str:
        return self.pubkey.hex()

    @property
    def short_id(self) -> str:
        return self.pubkey.hex()[:16]

    @property
    def routing_hash(self) -> bytes:
        """16-byte opaque routing digest used by ``BlindQuicRelay``."""
        return hashlib.blake2b(self.pubkey, digest_size=16, person=_ROUTE_HASH_PERSON).digest()

    def verify(self, data: bytes, signature: bytes) -> bool:
        return PublicIdentity.from_did(self.did).verify(data, signature)

    @classmethod
    def from_identity(cls, identity: Identity | PublicIdentity) -> QuicNodeId:
        pub = identity.public if isinstance(identity, Identity) else identity
        return cls(pubkey=pub.public_key, did=pub.did)

    @classmethod
    def from_did(cls, did: str) -> QuicNodeId:
        raw = pubkey_from_did(did)
        return cls(pubkey=raw, did=did_key_from_pubkey(raw))

    @classmethod
    def from_pubkey(cls, pubkey: bytes) -> QuicNodeId:
        raw = bytes(pubkey)
        if len(raw) != 32:
            raise ValueError(f"Ed25519 public key must be 32 bytes, got {len(raw)}")
        return cls(pubkey=raw, did=did_key_from_pubkey(raw))

    @classmethod
    def from_hex(cls, node_id_hex: str) -> QuicNodeId:
        raw = bytes.fromhex(node_id_hex.strip())
        return cls.from_pubkey(raw)


@dataclass(frozen=True)
class QuicStreamFrame:
    """Application stream frame carried inside an encrypted 1-RTT QUIC packet."""

    stream_id: int
    data: bytes
    fin: bool = True
    frame_type: int = FRAME_STREAM_FIN
    pkt_num: int = 0

    def encode_plaintext(self) -> bytes:
        ftype = FRAME_STREAM_FIN if (self.fin and self.frame_type in (FRAME_STREAM, FRAME_STREAM_FIN)) else self.frame_type
        fflags = 0x01 if self.fin else 0x00
        return _FRAME_HDR.pack(ftype & 0xFF, fflags, len(self.data)) + self.data

    @classmethod
    def decode_plaintext(cls, raw: bytes, *, stream_id: int, pkt_num: int = 0) -> QuicStreamFrame:
        if len(raw) < _FRAME_HDR.size:
            raise QuicAuthError("truncated QUIC stream frame plaintext")
        ftype, fflags, plen = _FRAME_HDR.unpack_from(raw, 0)
        body = raw[_FRAME_HDR.size :]
        if len(body) != plen:
            raise QuicAuthError(f"QUIC stream frame length mismatch: header={plen}, got={len(body)}")
        fin = bool(fflags & 0x01) or (ftype == FRAME_STREAM_FIN)
        return cls(stream_id=stream_id, data=body, fin=fin, frame_type=ftype, pkt_num=pkt_num)


def _derive_session_material(
    shared_secret: bytes,
    transcript_hash: bytes,
    alpn: str,
) -> tuple[bytes, bytes, bytes, bytes, bytes]:
    """Derive directional ChaCha20Poly1305 keys, 12B IVs, and finish MAC key via HKDF-SHA256."""
    okm = HKDF(
        algorithm=hashes.SHA256(),
        length=32 + 12 + 32 + 12 + 32,
        salt=transcript_hash,
        info=_HANDSHAKE_DOMAIN + b"|keys|" + alpn.encode("utf-8"),
    ).derive(shared_secret)
    c2s_key = okm[0:32]
    c2s_iv = okm[32:44]
    s2c_key = okm[44:76]
    s2c_iv = okm[76:88]
    finish_key = okm[88:120]
    return c2s_key, c2s_iv, s2c_key, s2c_iv, finish_key


def _make_quic_nonce(iv_12b: bytes, pkt_num: int) -> bytes:
    """RFC 9001 Section 5.3 nonce construction: ``iv_12b XOR (0^64 || pkt_num_32b)``."""
    pn_padded = b"\x00" * 8 + struct.pack("!I", pkt_num & 0xFFFFFFFF)
    return bytes(a ^ b for a, b in zip(iv_12b, pn_padded, strict=True))


def _client_hello_transcript(
    *,
    alpn: str,
    conn_id_c: bytes,
    nonce_c: bytes,
    eph_c_pub: bytes,
    client_pubkey: bytes,
    target_hash: bytes,
) -> bytes:
    alpn_b = alpn.encode("utf-8")
    return (
        _HANDSHAKE_DOMAIN
        + b"|CH|"
        + struct.pack("!B", len(alpn_b))
        + alpn_b
        + conn_id_c
        + nonce_c
        + eph_c_pub
        + client_pubkey
        + target_hash
    )


def _server_hello_transcript_hash(
    ch_transcript: bytes,
    *,
    conn_id_s: bytes,
    nonce_s: bytes,
    eph_s_pub: bytes,
    server_pubkey: bytes,
) -> bytes:
    h = hashlib.sha256()
    h.update(ch_transcript)
    h.update(b"|SH|")
    h.update(conn_id_s)
    h.update(nonce_s)
    h.update(eph_s_pub)
    h.update(server_pubkey)
    return h.digest()


def _pack_client_hello(
    *,
    conn_id_c: bytes,
    alpn: str,
    nonce_c: bytes,
    eph_c_pub: bytes,
    client_pubkey: bytes,
    target_hash: bytes,
    sig_c: bytes,
) -> bytes:
    alpn_b = alpn.encode("utf-8")
    if len(alpn_b) > 255:
        raise ValueError("ALPN too long")
    return (
        _CLIENT_HELLO_PREFIX.pack(PKT_CLIENT_HELLO, conn_id_c, QUIC_VERSION_1, len(alpn_b))
        + alpn_b
        + nonce_c
        + eph_c_pub
        + client_pubkey
        + target_hash
        + sig_c
    )


def _unpack_client_hello(raw: bytes) -> tuple[bytes, int, str, bytes, bytes, bytes, bytes, bytes]:
    if len(raw) < _CLIENT_HELLO_PREFIX.size + 16 + 32 + 32 + 16 + 64:
        raise QuicAuthError("truncated QUIC ClientHello")
    flags, conn_id_c, ver, alpn_len = _CLIENT_HELLO_PREFIX.unpack_from(raw, 0)
    if flags != PKT_CLIENT_HELLO or ver != QUIC_VERSION_1:
        raise QuicAuthError("invalid QUIC ClientHello header")
    off = _CLIENT_HELLO_PREFIX.size
    expected_len = off + alpn_len + 16 + 32 + 32 + 16 + 64
    if len(raw) != expected_len:
        raise QuicAuthError("malformed QUIC ClientHello length")
    alpn = raw[off : off + alpn_len].decode("utf-8")
    off += alpn_len
    nonce_c = raw[off : off + 16]
    off += 16
    eph_c_pub = raw[off : off + 32]
    off += 32
    client_pubkey = raw[off : off + 32]
    off += 32
    target_hash = raw[off : off + 16]
    off += 16
    sig_c = raw[off : off + 64]
    return conn_id_c, ver, alpn, nonce_c, eph_c_pub, client_pubkey, target_hash, sig_c


def is_valid_quic_ciphertext(datagram: bytes) -> bool:
    """Strict ciphertext-only packet gate for ``BlindQuicRelay``.

    Accepts ONLY RFC 9000-style QUIC handshake frames or 1-RTT encrypted short-header
    frames with sufficient AEAD tag overhead. Rejects plaintext JSON/ASCII or
    malformed payloads fail-closed.
    """
    if not isinstance(datagram, (bytes, bytearray)) or len(datagram) < _AUTH_REJECT_STRUCT.size:
        return False
    first = datagram[0]
    if first == QUIC_SHORT_HEADER_FLAGS:
        return len(datagram) >= _MIN_SHORT_PKT_LEN
    if first == PKT_CLIENT_HELLO:
        if len(datagram) < _CLIENT_HELLO_PREFIX.size + 160:
            return False
        _, _, ver, alpn_len = _CLIENT_HELLO_PREFIX.unpack_from(datagram, 0)
        return ver == QUIC_VERSION_1 and len(datagram) == _CLIENT_HELLO_PREFIX.size + alpn_len + 160
    if first == PKT_SERVER_HELLO:
        if len(datagram) != _SERVER_HELLO_STRUCT.size:
            return False
        ver = struct.unpack_from("!I", datagram, 17)[0]
        return ver == QUIC_VERSION_1
    if first == PKT_CLIENT_FINISH:
        if len(datagram) != _CLIENT_FINISH_STRUCT.size:
            return False
        ver = struct.unpack_from("!I", datagram, 9)[0]
        return ver == QUIC_VERSION_1
    if first == PKT_AUTH_REJECT:
        if len(datagram) != _AUTH_REJECT_STRUCT.size:
            return False
        ver = struct.unpack_from("!I", datagram, 9)[0]
        return ver == QUIC_VERSION_1
    return False


class InProcessQuicBus:
    """Deterministic in-process datagram bus for sandboxed CI and packet-inspection tests."""

    def __init__(self, *, capture: bool = False) -> None:
        self._lock = threading.RLock()
        self._endpoints: dict[tuple[str, int], Callable[[bytes, tuple[str, int]], None]] = {}
        self._relay_addrs: set[tuple[str, int]] = set()
        self._blocked_pairs: set[tuple[tuple[str, int], tuple[str, int]]] = set()
        self._blocked_direct: set[tuple[str, int]] = set()
        self._next_port = 10000
        self._capture = bool(capture)
        self.captured_packets: list[tuple[tuple[str, int], tuple[str, int], bytes]] = []

    def bind(
        self,
        handler: Callable[[bytes, tuple[str, int]], None],
        *,
        host: str = "inproc",
        port: int = 0,
        is_relay: bool = False,
    ) -> tuple[str, int]:
        with self._lock:
            if port == 0:
                self._next_port += 1
                port = self._next_port
            addr = (host, port)
            self._endpoints[addr] = handler
            if is_relay:
                self._relay_addrs.add(addr)
            return addr

    def unbind(self, addr: tuple[str, int]) -> None:
        with self._lock:
            self._endpoints.pop(addr, None)
            self._relay_addrs.discard(addr)

    def block_direct(self, addr: tuple[str, int]) -> None:
        """Simulate NAT/firewall blocking direct delivery to ``addr`` (blind relay still reaches it)."""
        with self._lock:
            self._blocked_direct.add(addr)

    def unblock_direct(self, addr: tuple[str, int]) -> None:
        with self._lock:
            self._blocked_direct.discard(addr)

    def block_pair(self, src: tuple[str, int], dst: tuple[str, int]) -> None:
        with self._lock:
            self._blocked_pairs.add((src, dst))
            self._blocked_pairs.add((dst, src))

    def send(self, src: tuple[str, int], dst: tuple[str, int], data: bytes) -> bool:
        raw = bytes(data)
        with self._lock:
            if self._capture:
                self.captured_packets.append((src, dst, raw))
            if (src, dst) in self._blocked_pairs:
                return False
            if dst in self._blocked_direct and src not in self._relay_addrs:
                return False
            handler = self._endpoints.get(dst)
        if handler is None:
            return False
        handler(raw, src)
        return True


class BlindQuicRelay:
    """Stateless ciphertext-only QUIC packet passthrough relay.

    Holds ZERO private keys, ZERO session keys, NEVER decrypts payloads, stores
    ZERO user bytes (``stored_user_bytes == 0``), and drops any non-QUIC/plaintext
    frame fail-closed.
    """

    def __init__(
        self,
        *,
        host: str = "127.0.0.1",
        port: int = 0,
        bus: InProcessQuicBus | None = None,
    ) -> None:
        self._lock = threading.RLock()
        self._routes: dict[bytes, tuple[str, int]] = {}  # 16B opaque routing hash -> addr
        self._bus = bus
        self._sock: socket.socket | None = None
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self.forwarded_packets: int = 0
        self.forwarded_bytes: int = 0
        self.rejected_plaintext_packets: int = 0
        self.address: tuple[str, int]
        self.transport_mode: str

        if bus is not None:
            self.address = bus.bind(self._on_datagram, host="relay-inproc", port=port, is_relay=True)
            self.transport_mode = "inprocess"
        else:
            try:
                sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
                sock.bind((host, port))
                sock.settimeout(0.05)
                self._sock = sock
                self.address = sock.getsockname()
                self.transport_mode = "udp"
                self._thread = threading.Thread(target=self._udp_loop, daemon=True, name="secdogie-blind-relay")
                self._thread.start()
            except OSError:
                fallback = InProcessQuicBus()
                self._bus = fallback
                self.address = fallback.bind(self._on_datagram, host="relay-inproc", port=port, is_relay=True)
                self.transport_mode = "inprocess"

    @property
    def stored_user_bytes(self) -> int:
        """Stateless blind relay NEVER buffers or stores any user payload bytes."""
        return 0

    @property
    def registered_peers(self) -> int:
        with self._lock:
            return len(self._routes)

    def _udp_loop(self) -> None:
        assert self._sock is not None
        while not self._stop.is_set():
            try:
                data, addr = self._sock.recvfrom(_MAX_UDP_DATAGRAM)
            except TimeoutError:
                continue
            except OSError:
                break
            self._on_datagram(data, addr)

    def _send_raw(self, dst: tuple[str, int], data: bytes) -> None:
        if self._bus is not None:
            self._bus.send(self.address, dst, data)
        elif self._sock is not None:
            try:
                self._sock.sendto(data, dst)
            except OSError:
                pass

    def _on_datagram(self, raw: bytes, src: tuple[str, int]) -> None:
        if len(raw) == _RELAY_REG_LEN and raw[:4] == _RELAY_REG_MAGIC:
            route_hash = raw[4:20]
            with self._lock:
                self._routes[route_hash] = src
            return

        if len(raw) > _RELAY_FWD_HEADER_LEN and raw[:4] == _RELAY_FWD_MAGIC:
            dst_hash = raw[4:20]
            src_hash = raw[20:36]
            quic_payload = raw[36:]
            if not is_valid_quic_ciphertext(quic_payload):
                with self._lock:
                    self.rejected_plaintext_packets += 1
                return
            with self._lock:
                self._routes[src_hash] = src
                dst_addr = self._routes.get(dst_hash)
                if dst_addr is None:
                    return
                self.forwarded_packets += 1
                self.forwarded_bytes += len(quic_payload)
            # Forward opaque ciphertext with routing wrapper intact; zero payload retention
            self._send_raw(dst_addr, raw)
            return

        # Any non-relay or plaintext datagram is rejected fail-closed
        with self._lock:
            self.rejected_plaintext_packets += 1

    def inspect_packet(self, datagram: bytes) -> bool:
        """Check whether an opaque payload satisfies the blind relay's ciphertext-only gate."""
        ok = is_valid_quic_ciphertext(datagram)
        if not ok:
            with self._lock:
                self.rejected_plaintext_packets += 1
        return ok

    def close(self) -> None:
        self._stop.set()
        if self._bus is not None:
            self._bus.unbind(self.address)
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None
        if self._thread is not None and threading.current_thread() is not self._thread:
            self._thread.join(timeout=1.0)

    def __enter__(self) -> BlindQuicRelay:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()


class QuicConnection:
    """Mutually authenticated, forward-secret RFC 9000 QUIC-framed connection."""

    def __init__(
        self,
        *,
        peer: QuicPeer,
        local_conn_id: bytes,
        remote_conn_id: bytes,
        remote_node_id: QuicNodeId,
        remote_addr: tuple[str, int],
        send_key: bytes,
        send_iv: bytes,
        recv_key: bytes,
        recv_iv: bytes,
        alpn: str,
        is_initiator: bool,
        via_relay: bool = False,
        max_chunk_bytes: int = _DEFAULT_MAX_CHUNK_BYTES,
    ) -> None:
        self._peer = peer
        self.local_conn_id = local_conn_id
        self.remote_conn_id = remote_conn_id
        self.remote_node_id = remote_node_id
        self.remote_addr = remote_addr
        self.alpn = alpn
        self.is_initiator = is_initiator
        self.via_relay = via_relay
        self.max_chunk_bytes = max(256, int(max_chunk_bytes))

        self._send_aead = ChaCha20Poly1305(send_key)
        self._send_iv = send_iv
        self._recv_aead = ChaCha20Poly1305(recv_key)
        self._recv_iv = recv_iv
        self._lock = threading.RLock()
        self._next_pkt_num = 1
        self._next_stream_id = 0 if is_initiator else 1  # RFC 9000 client=even, server=odd
        self._replay = ReplayWindow(size=2048)
        self._reassembly: dict[int, bytearray] = {}
        self._inbox: queue.Queue[QuicStreamFrame] = queue.Queue()
        self._closed = False
        self.packets_sent: int = 0
        self.packets_received: int = 0
        self.packets_rejected: int = 0
        self.established_at: float = time.monotonic()

    @property
    def is_closed(self) -> bool:
        return self._closed

    def encrypt_frame(self, frame: QuicStreamFrame, *, pkt_num: int | None = None) -> bytes:
        """Encrypt one ``QuicStreamFrame`` into an RFC 9000 1-RTT short-header packet."""
        with self._lock:
            if pkt_num is None:
                pn = self._next_pkt_num
                self._next_pkt_num += 1
            else:
                pn = int(pkt_num)
        header = _SHORT_HDR.pack(QUIC_SHORT_HEADER_FLAGS, self.remote_conn_id, pn & 0xFFFFFFFF, frame.stream_id & 0xFFFFFFFF)
        nonce = _make_quic_nonce(self._send_iv, pn)
        ciphertext = self._send_aead.encrypt(nonce, frame.encode_plaintext(), header)
        return header + ciphertext

    def decrypt_packet(self, raw: bytes) -> QuicStreamFrame:
        """Authenticate header AAD, check replay window, and decrypt a 1-RTT packet."""
        if len(raw) < _MIN_SHORT_PKT_LEN:
            with self._lock:
                self.packets_rejected += 1
            raise QuicAuthError("truncated 1-RTT QUIC packet")
        header = raw[: _SHORT_HDR.size]
        flags, conn_id, pkt_num, stream_id = _SHORT_HDR.unpack(header)
        if flags != QUIC_SHORT_HEADER_FLAGS or conn_id != self.local_conn_id:
            with self._lock:
                self.packets_rejected += 1
            raise QuicAuthError("QUIC short header mismatch")
        nonce = _make_quic_nonce(self._recv_iv, pkt_num)
        ciphertext = raw[_SHORT_HDR.size :]
        try:
            plaintext = self._recv_aead.decrypt(nonce, ciphertext, header)
        except InvalidTag as exc:
            with self._lock:
                self.packets_rejected += 1
            raise QuicAuthError("QUIC AEAD tag verification failed (tampered header or payload)") from exc

        with self._lock:
            if not self._replay.accept(pkt_num):
                self.packets_rejected += 1
                raise QuicAuthError(f"replayed QUIC packet number {pkt_num}")
            self.packets_received += 1
        return QuicStreamFrame.decode_plaintext(plaintext, stream_id=stream_id, pkt_num=pkt_num)

    def _deliver_encrypted(self, raw: bytes) -> QuicStreamFrame | None:
        frame = self.decrypt_packet(raw)
        if frame.frame_type == FRAME_CONN_CLOSE:
            self._closed = True
            return None
        if frame.frame_type == FRAME_PING:
            return None
        with self._lock:
            if not frame.fin:
                buf = self._reassembly.setdefault(frame.stream_id, bytearray())
                buf.extend(frame.data)
                return None
            prev = self._reassembly.pop(frame.stream_id, None)
            if prev is not None:
                prev.extend(frame.data)
                completed = QuicStreamFrame(
                    stream_id=frame.stream_id,
                    data=bytes(prev),
                    fin=True,
                    frame_type=FRAME_STREAM_FIN,
                    pkt_num=frame.pkt_num,
                )
            else:
                completed = frame
        self._inbox.put(completed)
        return completed

    def send_stream(self, data: bytes, *, stream_id: int | None = None, fin: bool = True) -> int:
        """Send an encrypted stream message (auto-chunked if larger than ``max_chunk_bytes``)."""
        if self._closed:
            raise QuicTransportError("QUIC connection is closed")
        payload = bytes(data)
        with self._lock:
            if stream_id is None:
                sid = self._next_stream_id
                self._next_stream_id += 4  # RFC 9000 bidirectional stream ID increment
            else:
                sid = int(stream_id)

        if not payload:
            frame = QuicStreamFrame(stream_id=sid, data=b"", fin=fin, frame_type=FRAME_STREAM_FIN if fin else FRAME_STREAM)
            pkt = self.encrypt_frame(frame)
            self._transmit(pkt)
            return sid

        chunk_sz = self.max_chunk_bytes
        total = len(payload)
        for off in range(0, total, chunk_sz):
            chunk = payload[off : off + chunk_sz]
            is_last = (off + chunk_sz) >= total
            frame_fin = fin and is_last
            ftype = FRAME_STREAM_FIN if frame_fin else FRAME_STREAM
            pkt = self.encrypt_frame(QuicStreamFrame(stream_id=sid, data=chunk, fin=frame_fin, frame_type=ftype))
            self._transmit(pkt)
        return sid

    def _transmit(self, pkt: bytes) -> None:
        with self._lock:
            self.packets_sent += 1
        if self.via_relay:
            self._peer._send_via_relay(self.remote_node_id.routing_hash, pkt)
        else:
            self._peer._send_raw(self.remote_addr, pkt)

    def recv_stream(self, timeout: float = 3.0) -> QuicStreamFrame:
        try:
            return self._inbox.get(timeout=timeout)
        except queue.Empty as exc:
            raise QuicTransportError("timed out waiting for QUIC stream frame") from exc

    def close(self) -> None:
        if self._closed:
            return
        try:
            pkt = self.encrypt_frame(QuicStreamFrame(stream_id=0, data=b"", fin=True, frame_type=FRAME_CONN_CLOSE))
            self._transmit(pkt)
        except Exception:  # noqa: BLE001
            pass
        self._closed = True


@dataclass
class _PendingOutbound:
    conn_id_c: bytes
    nonce_c: bytes
    eph_priv: X25519PrivateKey
    ch_transcript: bytes
    expected_node_id: QuicNodeId | None
    remote_addr: tuple[str, int]
    via_relay: bool
    event: threading.Event
    connection: QuicConnection | None = None
    error: Exception | None = None


@dataclass
class _PendingInbound:
    conn_id_s: bytes
    conn_id_c: bytes
    client_node_id: QuicNodeId
    remote_addr: tuple[str, int]
    via_relay: bool
    c2s_key: bytes
    c2s_iv: bytes
    s2c_key: bytes
    s2c_iv: bytes
    expected_client_verify: bytes


class QuicPeer:
    """Iroh-model Ed25519 NodeID QUIC peer supporting direct UDP, in-process bus, and blind relay."""

    def __init__(
        self,
        identity: Identity,
        *,
        allowlist: Allowlist,
        host: str = "127.0.0.1",
        port: int = 0,
        alpn: str = ALPN_SKILL_SYNC,
        bus: InProcessQuicBus | None = None,
        relay_addr: tuple[str, int] | None = None,
        on_stream: Callable[[QuicConnection, QuicStreamFrame], None] | None = None,
    ) -> None:
        self.identity = identity
        self.node_id = QuicNodeId.from_identity(identity)
        self.allowlist = require_trust(allowlist, "QuicPeer allowlist")
        self.alpn = str(alpn)
        self.relay_addr = relay_addr
        self._on_stream = on_stream

        self._lock = threading.RLock()
        self._connections: dict[bytes, QuicConnection] = {}  # local_conn_id -> QuicConnection
        self._peer_conns: dict[str, QuicConnection] = {}  # remote_did -> latest QuicConnection
        self._pending_out: dict[bytes, _PendingOutbound] = {}
        self._pending_in: dict[bytes, _PendingInbound] = {}
        self._stream_inbox: queue.Queue[tuple[QuicConnection, QuicStreamFrame]] = queue.Queue()
        self._stop = threading.Event()
        self._bus = bus
        self._sock: socket.socket | None = None
        self._thread: threading.Thread | None = None
        self.auth_rejections: int = 0
        self.address: tuple[str, int]
        self.transport_mode: str

        if bus is not None:
            self.address = bus.bind(self._on_datagram, host="peer-inproc", port=port)
            self.transport_mode = "inprocess"
        else:
            try:
                sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
                sock.bind((host, port))
                sock.settimeout(0.05)
                self._sock = sock
                self.address = sock.getsockname()
                self.transport_mode = "udp"
                self._thread = threading.Thread(
                    target=self._udp_loop,
                    daemon=True,
                    name=f"secdogie-quic-{self.node_id.short_id[:8]}",
                )
                self._thread.start()
            except OSError:
                fallback = InProcessQuicBus()
                self._bus = fallback
                self.address = fallback.bind(self._on_datagram, host="peer-inproc", port=port)
                self.transport_mode = "inprocess"

        if self.relay_addr is not None:
            self.register_relay(self.relay_addr)

    @property
    def did(self) -> str:
        return self.node_id.did

    @property
    def aioquic_available(self) -> bool:
        return HAS_AIOQUIC

    def set_stream_handler(self, handler: Callable[[QuicConnection, QuicStreamFrame], None] | None) -> None:
        self._on_stream = handler

    def register_relay(self, relay_addr: tuple[str, int]) -> None:
        """Register this peer's opaque 16-byte routing hash with a ``BlindQuicRelay``."""
        self.relay_addr = relay_addr
        self._send_raw(relay_addr, _RELAY_REG_MAGIC + self.node_id.routing_hash)

    def _udp_loop(self) -> None:
        assert self._sock is not None
        while not self._stop.is_set():
            try:
                data, addr = self._sock.recvfrom(_MAX_UDP_DATAGRAM)
            except TimeoutError:
                continue
            except OSError:
                break
            self._on_datagram(data, addr)

    def _send_raw(self, dst: tuple[str, int], data: bytes) -> bool:
        if self._bus is not None:
            return self._bus.send(self.address, dst, data)
        if self._sock is not None:
            try:
                self._sock.sendto(data, dst)
                return True
            except OSError:
                return False
        return False

    def send_raw_datagram(self, dst: tuple[str, int], data: bytes) -> bool:
        """Transmit raw bytes to ``dst`` (for diagnostics and adversarial framing tests)."""
        return self._send_raw(dst, data)

    def _send_via_relay(self, dest_routing_hash: bytes, quic_datagram: bytes) -> bool:
        if self.relay_addr is None:
            raise QuicTransportError("no blind relay configured")
        wrapped = _RELAY_FWD_MAGIC + dest_routing_hash + self.node_id.routing_hash + quic_datagram
        return self._send_raw(self.relay_addr, wrapped)

    def _on_datagram(self, raw: bytes, src: tuple[str, int]) -> None:
        if not raw:
            return
        via_relay = False
        if len(raw) > _RELAY_FWD_HEADER_LEN and raw[:4] == _RELAY_FWD_MAGIC:
            dst_hash = raw[4:20]
            if dst_hash != self.node_id.routing_hash:
                return
            via_relay = True
            raw = raw[36:]
            if not raw:
                return

        first = raw[0]
        if first == QUIC_SHORT_HEADER_FLAGS:
            self._handle_short_packet(raw)
        elif first == PKT_CLIENT_HELLO:
            self._handle_client_hello(raw, src, via_relay=via_relay)
        elif first == PKT_SERVER_HELLO:
            self._handle_server_hello(raw)
        elif first == PKT_CLIENT_FINISH:
            self._handle_client_finish(raw)
        elif first == PKT_AUTH_REJECT:
            self._handle_auth_reject(raw)
        else:
            with self._lock:
                self.auth_rejections += 1

    def _send_auth_reject(
        self,
        conn_id_c: bytes,
        code: int,
        src: tuple[str, int],
        *,
        via_relay: bool,
        target_hash: bytes | None,
    ) -> None:
        pkt = _AUTH_REJECT_STRUCT.pack(PKT_AUTH_REJECT, conn_id_c, QUIC_VERSION_1, code & 0xFF)
        if via_relay and target_hash is not None and self.relay_addr is not None:
            self._send_via_relay(target_hash, pkt)
        else:
            self._send_raw(src, pkt)

    def _handle_client_hello(self, raw: bytes, src: tuple[str, int], *, via_relay: bool) -> None:
        try:
            conn_id_c, _ver, alpn, nonce_c, eph_c_pub_bytes, client_pubkey, target_hash, sig_c = _unpack_client_hello(raw)
            client_node = QuicNodeId.from_pubkey(client_pubkey)
        except (QuicAuthError, ValueError):
            with self._lock:
                self.auth_rejections += 1
            return

        if alpn != self.alpn:
            with self._lock:
                self.auth_rejections += 1
            self._send_auth_reject(
                conn_id_c,
                AUTH_ERR_ALPN_MISMATCH,
                src,
                via_relay=via_relay,
                target_hash=client_node.routing_hash,
            )
            return

        if target_hash != bytes(16) and target_hash != self.node_id.routing_hash:
            with self._lock:
                self.auth_rejections += 1
            self._send_auth_reject(
                conn_id_c,
                AUTH_ERR_UNAUTHORIZED,
                src,
                via_relay=via_relay,
                target_hash=client_node.routing_hash,
            )
            return

        # Strict mutual NodeID allowlist check (fail-closed before deriving any session keys)
        if not self.allowlist.contains(client_node.did):
            with self._lock:
                self.auth_rejections += 1
            self._send_auth_reject(
                conn_id_c,
                AUTH_ERR_UNAUTHORIZED,
                src,
                via_relay=via_relay,
                target_hash=client_node.routing_hash,
            )
            return

        ch_transcript = _client_hello_transcript(
            alpn=alpn,
            conn_id_c=conn_id_c,
            nonce_c=nonce_c,
            eph_c_pub=eph_c_pub_bytes,
            client_pubkey=client_pubkey,
            target_hash=target_hash,
        )
        if not client_node.verify(ch_transcript, sig_c):
            with self._lock:
                self.auth_rejections += 1
            self._send_auth_reject(
                conn_id_c,
                AUTH_ERR_BAD_SIGNATURE,
                src,
                via_relay=via_relay,
                target_hash=client_node.routing_hash,
            )
            return

        try:
            eph_c_pub = X25519PublicKey.from_public_bytes(eph_c_pub_bytes)
        except ValueError:
            with self._lock:
                self.auth_rejections += 1
            return

        eph_s_priv = X25519PrivateKey.generate()
        eph_s_pub_bytes = eph_s_priv.public_key().public_bytes(
            encoding=serialization.Encoding.Raw,
            format=serialization.PublicFormat.Raw,
        )
        shared_secret = eph_s_priv.exchange(eph_c_pub)
        conn_id_s = os.urandom(8)
        nonce_s = os.urandom(16)
        transcript_hash = _server_hello_transcript_hash(
            ch_transcript,
            conn_id_s=conn_id_s,
            nonce_s=nonce_s,
            eph_s_pub=eph_s_pub_bytes,
            server_pubkey=self.node_id.pubkey,
        )
        sig_s = self.identity.sign(transcript_hash)
        c2s_key, c2s_iv, s2c_key, s2c_iv, finish_key = _derive_session_material(shared_secret, transcript_hash, alpn)
        server_verify = hmac.new(finish_key, b"server-finish|" + transcript_hash, hashlib.sha256).digest()
        expected_client_verify = hmac.new(finish_key, b"client-finish|" + transcript_hash, hashlib.sha256).digest()

        pending = _PendingInbound(
            conn_id_s=conn_id_s,
            conn_id_c=conn_id_c,
            client_node_id=client_node,
            remote_addr=src,
            via_relay=via_relay,
            c2s_key=c2s_key,
            c2s_iv=c2s_iv,
            s2c_key=s2c_key,
            s2c_iv=s2c_iv,
            expected_client_verify=expected_client_verify,
        )
        with self._lock:
            self._pending_in[conn_id_s] = pending

        sh_pkt = _SERVER_HELLO_STRUCT.pack(
            PKT_SERVER_HELLO,
            conn_id_c,
            conn_id_s,
            QUIC_VERSION_1,
            nonce_s,
            eph_s_pub_bytes,
            self.node_id.pubkey,
            sig_s,
            server_verify,
        )
        if via_relay:
            self._send_via_relay(client_node.routing_hash, sh_pkt)
        else:
            self._send_raw(src, sh_pkt)

    def _handle_server_hello(self, raw: bytes) -> None:
        if len(raw) != _SERVER_HELLO_STRUCT.size:
            return
        (
            flags,
            conn_id_c,
            conn_id_s,
            ver,
            nonce_s,
            eph_s_pub_bytes,
            server_pubkey,
            sig_s,
            server_verify,
        ) = _SERVER_HELLO_STRUCT.unpack(raw)
        if flags != PKT_SERVER_HELLO or ver != QUIC_VERSION_1:
            return

        with self._lock:
            pending = self._pending_out.get(conn_id_c)
        if pending is None:
            return

        try:
            server_node = QuicNodeId.from_pubkey(server_pubkey)
            if pending.expected_node_id is not None and server_node.pubkey != pending.expected_node_id.pubkey:
                raise QuicAuthError("remote Ed25519 NodeID does not match expected peer")
            if not self.allowlist.contains(server_node.did):
                raise QuicAuthError("remote Ed25519 NodeID not in local allowlist")
            transcript_hash = _server_hello_transcript_hash(
                pending.ch_transcript,
                conn_id_s=conn_id_s,
                nonce_s=nonce_s,
                eph_s_pub=eph_s_pub_bytes,
                server_pubkey=server_pubkey,
            )
            if not server_node.verify(transcript_hash, sig_s):
                raise QuicAuthError("invalid remote Ed25519 ServerHello signature")

            eph_s_pub = X25519PublicKey.from_public_bytes(eph_s_pub_bytes)
            shared_secret = pending.eph_priv.exchange(eph_s_pub)
            c2s_key, c2s_iv, s2c_key, s2c_iv, finish_key = _derive_session_material(
                shared_secret, transcript_hash, self.alpn
            )
            expected_sv = hmac.new(finish_key, b"server-finish|" + transcript_hash, hashlib.sha256).digest()
            if not hmac.compare_digest(server_verify, expected_sv):
                raise QuicAuthError("server handshake key confirmation failed")

            client_verify = hmac.new(finish_key, b"client-finish|" + transcript_hash, hashlib.sha256).digest()
            conn = QuicConnection(
                peer=self,
                local_conn_id=conn_id_c,
                remote_conn_id=conn_id_s,
                remote_node_id=server_node,
                remote_addr=pending.remote_addr,
                send_key=c2s_key,
                send_iv=c2s_iv,
                recv_key=s2c_key,
                recv_iv=s2c_iv,
                alpn=self.alpn,
                is_initiator=True,
                via_relay=pending.via_relay,
            )
            with self._lock:
                self._connections[conn_id_c] = conn
                self._peer_conns[server_node.did] = conn

            fin_pkt = _CLIENT_FINISH_STRUCT.pack(PKT_CLIENT_FINISH, conn_id_s, QUIC_VERSION_1, client_verify)
            if pending.via_relay:
                self._send_via_relay(server_node.routing_hash, fin_pkt)
            else:
                self._send_raw(pending.remote_addr, fin_pkt)

            pending.connection = conn
        except Exception as exc:  # noqa: BLE001
            with self._lock:
                self.auth_rejections += 1
            pending.error = exc if isinstance(exc, QuicError) else QuicAuthError(str(exc))
        finally:
            pending.event.set()

    def _handle_client_finish(self, raw: bytes) -> None:
        if len(raw) != _CLIENT_FINISH_STRUCT.size:
            return
        flags, conn_id_s, ver, client_verify = _CLIENT_FINISH_STRUCT.unpack(raw)
        if flags != PKT_CLIENT_FINISH or ver != QUIC_VERSION_1:
            return

        with self._lock:
            pending = self._pending_in.pop(conn_id_s, None)
        if pending is None:
            return

        if not hmac.compare_digest(client_verify, pending.expected_client_verify):
            with self._lock:
                self.auth_rejections += 1
            self._send_auth_reject(
                pending.conn_id_c,
                AUTH_ERR_BAD_FINISH,
                pending.remote_addr,
                via_relay=pending.via_relay,
                target_hash=pending.client_node_id.routing_hash,
            )
            return

        conn = QuicConnection(
            peer=self,
            local_conn_id=pending.conn_id_s,
            remote_conn_id=pending.conn_id_c,
            remote_node_id=pending.client_node_id,
            remote_addr=pending.remote_addr,
            send_key=pending.s2c_key,
            send_iv=pending.s2c_iv,
            recv_key=pending.c2s_key,
            recv_iv=pending.c2s_iv,
            alpn=self.alpn,
            is_initiator=False,
            via_relay=pending.via_relay,
        )
        with self._lock:
            self._connections[pending.conn_id_s] = conn
            self._peer_conns[pending.client_node_id.did] = conn

    def _handle_auth_reject(self, raw: bytes) -> None:
        if len(raw) != _AUTH_REJECT_STRUCT.size:
            return
        flags, conn_id_c, ver, code = _AUTH_REJECT_STRUCT.unpack(raw)
        if flags != PKT_AUTH_REJECT or ver != QUIC_VERSION_1:
            return
        with self._lock:
            pending = self._pending_out.get(conn_id_c)
        if pending is None:
            return
        msg = _AUTH_ERR_MESSAGES.get(code, f"remote peer rejected handshake (code={code})")
        pending.error = QuicAuthError(msg)
        pending.event.set()

    def _handle_short_packet(self, raw: bytes) -> None:
        if len(raw) < _MIN_SHORT_PKT_LEN:
            with self._lock:
                self.auth_rejections += 1
            return
        _flags, conn_id, _pn, _sid = _SHORT_HDR.unpack_from(raw, 0)
        with self._lock:
            conn = self._connections.get(conn_id)
        if conn is None:
            with self._lock:
                self.auth_rejections += 1
            return
        try:
            completed = conn._deliver_encrypted(raw)
        except QuicAuthError:
            with self._lock:
                self.auth_rejections += 1
            return
        if completed is not None:
            if self._on_stream is not None:
                self._on_stream(conn, completed)
            else:
                self._stream_inbox.put((conn, completed))

    def connect(
        self,
        remote_addr: tuple[str, int] | None = None,
        *,
        expected_node_id: QuicNodeId | str | None = None,
        via_relay: bool = False,
        timeout: float = 3.0,
    ) -> QuicConnection:
        """Open a mutually authenticated, encrypted QUIC connection to a remote peer."""
        exp_node: QuicNodeId | None = None
        if isinstance(expected_node_id, QuicNodeId):
            exp_node = expected_node_id
        elif isinstance(expected_node_id, str) and expected_node_id:
            exp_node = (
                QuicNodeId.from_did(expected_node_id)
                if expected_node_id.startswith("did:key:")
                else QuicNodeId.from_hex(expected_node_id)
            )

        if exp_node is not None and not self.allowlist.contains(exp_node.did):
            raise QuicAuthError(f"target peer {exp_node.did} is not in local allowlist")
        if via_relay:
            if self.relay_addr is None:
                raise QuicTransportError("via_relay=True requires relay_addr to be configured")
            if exp_node is None:
                raise ValueError("via_relay=True requires expected_node_id to route ciphertext")
            target_addr = self.relay_addr
            target_hash = exp_node.routing_hash
        else:
            if remote_addr is None:
                raise ValueError("direct connect requires remote_addr")
            target_addr = remote_addr
            target_hash = exp_node.routing_hash if exp_node is not None else bytes(16)

        conn_id_c = os.urandom(8)
        nonce_c = os.urandom(16)
        eph_priv = X25519PrivateKey.generate()
        eph_pub_bytes = eph_priv.public_key().public_bytes(
            encoding=serialization.Encoding.Raw,
            format=serialization.PublicFormat.Raw,
        )
        ch_transcript = _client_hello_transcript(
            alpn=self.alpn,
            conn_id_c=conn_id_c,
            nonce_c=nonce_c,
            eph_c_pub=eph_pub_bytes,
            client_pubkey=self.node_id.pubkey,
            target_hash=target_hash,
        )
        sig_c = self.identity.sign(ch_transcript)
        ch_pkt = _pack_client_hello(
            conn_id_c=conn_id_c,
            alpn=self.alpn,
            nonce_c=nonce_c,
            eph_c_pub=eph_pub_bytes,
            client_pubkey=self.node_id.pubkey,
            target_hash=target_hash,
            sig_c=sig_c,
        )

        pending = _PendingOutbound(
            conn_id_c=conn_id_c,
            nonce_c=nonce_c,
            eph_priv=eph_priv,
            ch_transcript=ch_transcript,
            expected_node_id=exp_node,
            remote_addr=target_addr,
            via_relay=via_relay,
            event=threading.Event(),
        )
        with self._lock:
            self._pending_out[conn_id_c] = pending

        try:
            if via_relay:
                ok = self._send_via_relay(target_hash, ch_pkt)
            else:
                ok = self._send_raw(target_addr, ch_pkt)
            if not ok:
                raise QuicTransportError("failed to send QUIC ClientHello datagram")
            if not pending.event.wait(timeout=timeout):
                raise QuicTransportError("QUIC handshake timed out")
            if pending.error is not None:
                raise pending.error
            if pending.connection is None:
                raise QuicAuthError("QUIC handshake did not produce an authenticated connection")
            # Give UDP loopback server thread a tiny moment to process ClientFinish
            if self.transport_mode == "udp":
                time.sleep(0.005)
            return pending.connection
        finally:
            with self._lock:
                self._pending_out.pop(conn_id_c, None)

    def connection_for(self, remote_did: str) -> QuicConnection | None:
        with self._lock:
            return self._peer_conns.get(remote_did)

    def wait_for_connection(self, remote_did: str, timeout: float = 2.0) -> QuicConnection:
        """Wait until an authenticated connection from ``remote_did`` is established."""
        deadline = time.monotonic() + float(timeout)
        while time.monotonic() < deadline:
            conn = self.connection_for(remote_did)
            if conn is not None:
                return conn
            time.sleep(0.005)
        raise QuicTransportError(f"timed out waiting for peer connection from {remote_did}")

    def recv_stream(self, timeout: float = 3.0) -> tuple[QuicConnection, QuicStreamFrame]:
        try:
            return self._stream_inbox.get(timeout=timeout)
        except queue.Empty as exc:
            raise QuicTransportError("timed out waiting for inbound QUIC stream") from exc

    def close(self) -> None:
        self._stop.set()
        with self._lock:
            conns = list(self._connections.values())
            self._connections.clear()
            self._peer_conns.clear()
        for c in conns:
            c._closed = True
        if self._bus is not None:
            self._bus.unbind(self.address)
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None
        if self._thread is not None and threading.current_thread() is not self._thread:
            self._thread.join(timeout=1.0)

    def __enter__(self) -> QuicPeer:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()


__all__ = [
    "ALPN_SKILL_SYNC",
    "FRAME_CONN_CLOSE",
    "FRAME_PING",
    "FRAME_STREAM",
    "FRAME_STREAM_FIN",
    "HAS_AIOQUIC",
    "QUIC_SHORT_HEADER_FLAGS",
    "QUIC_VERSION_1",
    "BlindQuicRelay",
    "InProcessQuicBus",
    "QuicAuthError",
    "QuicConnection",
    "QuicError",
    "QuicNodeId",
    "QuicPeer",
    "QuicStreamFrame",
    "QuicTransportError",
    "is_valid_quic_ciphertext",
]
