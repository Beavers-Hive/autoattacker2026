"""BLE velocity sender: connects to 'AutoAttacker' and sends "L,R" (rad/s) as string."""

import asyncio
import logging
import os
import threading
import time

log = logging.getLogger(__name__)

# Nordic UART Service (NUS) RX — 多くの BLE デバイスが文字列受信に使用
# 上書き: 環境変数 GLIM_BLE_CHAR_UUID（未設定時は接続後に自動検出）
DEFAULT_CHAR_UUID = "6E400002-B5A3-F393-E0A9-E50E24DCCA9E"

DEVICE_NAME = "AutoAttacker"
BLE_SEND_HZ = 10  # 送信レート (Hz)
MIN_SEND_INTERVAL = 1.0 / BLE_SEND_HZ  # 秒


def _find_writable_characteristic(client) -> str | None:
    """接続済みクライアントから書き込み可能な characteristic UUID を1つ返す。"""
    try:
        for service in client.services:
            for char in service.characteristics:
                props = char.properties
                if not props:
                    continue
                # bleak のプロパティ表記のゆれに対応
                p = { str(x).lower().replace("-", "_") for x in props }
                if "write" in p or "write_without_response" in p:
                    return char.uuid
    except Exception as e:
        log.warning("BLE discover characteristics failed: %s", e)
    return None


async def _find_device_by_name():
    try:
        from bleak import BleakScanner
        devices = await BleakScanner.discover(timeout=5.0)
        for d in devices:
            name = (d.name or "").strip()
            if name == DEVICE_NAME:
                return d.address
    except Exception as e:
        log.warning("BLE scan failed: %s", e)
    return None


async def _run_sender_loop(
    preferred_char_uuid: str | None,
    send_queue: asyncio.Queue,
    stop_ev: asyncio.Event,
    status_ref: dict,
):
    from bleak import BleakClient

    address = None
    drop_warned = False
    last_write_time = 0.0
    write_char_uuid: str | None = None  # 実際に送信に使う UUID（接続後に決定）
    client_ref = {"client": None}
    status_ref["connected"] = False

    def on_disconnect(_client):
        log.warning("BLE disconnected: %s (will auto-reconnect)", DEVICE_NAME)
        client_ref["client"] = None
        status_ref["connected"] = False

    while not stop_ev.is_set():
        try:
            if address is None:
                address = await _find_device_by_name()
                if address is None:
                    log.debug("BLE device '%s' not found, retrying...", DEVICE_NAME)
                    await asyncio.sleep(2.0)
                    continue
                log.info("BLE found '%s' at %s", DEVICE_NAME, address)

            client = client_ref["client"]
            if client is None or not client.is_connected:
                try:
                    client = BleakClient(address, disconnected_callback=on_disconnect)
                    await client.connect(timeout=10.0)
                    client_ref["client"] = client
                    status_ref["connected"] = True
                    log.info("BLE connected to %s", DEVICE_NAME)

                    # 書き込み用 characteristic を決定（指定があればそれを使用、なければ自動検出）
                    write_char_uuid = None
                    if preferred_char_uuid:
                        for svc in client.services:
                            char = svc.get_characteristic(preferred_char_uuid)
                            if char and ("write" in char.properties or "write-without-response" in char.properties):
                                write_char_uuid = preferred_char_uuid
                                log.info("BLE using characteristic: %s", write_char_uuid)
                                break
                    if write_char_uuid is None:
                        write_char_uuid = _find_writable_characteristic(client)
                        if write_char_uuid:
                            log.info("BLE auto-selected writable characteristic: %s", write_char_uuid)
                    if not write_char_uuid:
                        log.warning("BLE: no writable characteristic found on device (disconnecting)")
                        print("[BLE] No writable characteristic found. Set GLIM_BLE_CHAR_UUID to the correct UUID.")
                        await client.disconnect()
                        client_ref["client"] = None
                        status_ref["connected"] = False
                        await asyncio.sleep(2.0)
                        continue

                    print("[BLE] Connected to AutoAttacker — velocity commands will be sent.")
                except Exception as e:
                    log.warning("BLE connect failed: %s (retrying...)", e)
                    client_ref["client"] = None
                    await asyncio.sleep(2.0)
                    continue

            try:
                payload = await asyncio.wait_for(send_queue.get(), timeout=0.5)
            except asyncio.TimeoutError:
                await asyncio.sleep(0.05)
                continue

            if payload is None:
                break

            # 送信直前に再接続で参照が外れていないか確認
            client = client_ref["client"]
            if client is None or not client.is_connected or not write_char_uuid:
                if not drop_warned:
                    print("[BLE] Not connected — velocity not sent (is AutoAttacker on and in range?)")
                    drop_warned = True
                continue
            drop_warned = False

            # 10 Hz に制限
            now = time.monotonic()
            elapsed = now - last_write_time
            if elapsed < MIN_SEND_INTERVAL:
                await asyncio.sleep(MIN_SEND_INTERVAL - elapsed)

            # レート制限待ちの間に届いた新しいコマンドがあれば最新のものだけ使用（古い指令を破棄）
            # ナビゲーターは 20 Hz でコマンドを追加するが BLE 送信は 10 Hz なので
            # キューが溜まると不要な遞延が発生する。最新のみ使用することでフィードバックまでの遅延を正になくす。
            while True:
                try:
                    payload = send_queue.get_nowait()
                except asyncio.QueueEmpty:
                    break

            data = payload.encode("utf-8")
            await client.write_gatt_char(write_char_uuid, data, response=False)
            last_write_time = time.monotonic()
        except asyncio.CancelledError:
            break
        except Exception as e:
            log.warning("BLE send error: %s (will reconnect)", e)
            c = client_ref["client"]
            client_ref["client"] = None
            status_ref["connected"] = False
            if c is not None:
                try:
                    if c.is_connected:
                        await c.disconnect()
                except Exception:
                    pass
            await asyncio.sleep(0.5)

    status_ref["connected"] = False
    client = client_ref["client"]
    if client and client.is_connected:
        try:
            await client.disconnect()
        except Exception:
            pass
    log.info("BLE sender stopped")


class BLEVelocitySender:
    """Thread-safe BLE sender: sends 'L,R' (rad/s) string to device 'AutoAttacker'."""

    def __init__(self, char_uuid: str = None):
        raw = (os.environ.get("GLIM_BLE_CHAR_UUID") or char_uuid or "").strip()
        self._char_uuid = raw if raw else None  # None = 接続後に自動検出
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._send_queue: asyncio.Queue | None = None
        self._stop_ev: asyncio.Event | None = None
        self._status_ref: dict = None  # {"connected": bool}, スレッド間で共有
        self._enabled = True

    def start(self):
        if self._thread is not None:
            return
        self._send_queue = asyncio.Queue()
        self._stop_ev = asyncio.Event()
        self._status_ref = {"connected": False}

        def run():
            self._loop = asyncio.new_event_loop()
            asyncio.set_event_loop(self._loop)
            try:
                self._loop.run_until_complete(
                    _run_sender_loop(
                        self._char_uuid,
                        self._send_queue,
                        self._stop_ev,
                        self._status_ref,
                    )
                )
            finally:
                self._loop.close()

        self._thread = threading.Thread(target=run, daemon=True)
        self._thread.start()
        log.info("BLE velocity sender started (device=%s)", DEVICE_NAME)

    def stop(self):
        if self._thread is None:
            return
        self._stop_ev.set()
        if self._send_queue is not None:
            try:
                self._loop.call_soon_threadsafe(self._send_queue.put_nowait, None)
            except Exception:
                pass
        self._thread.join(timeout=3.0)
        self._thread = None
        self._loop = None
        self._send_queue = None
        self._stop_ev = None
        self._status_ref = None

    def get_status(self) -> dict:
        """現在の BLE 接続状態。スレッドセーフ（読み取りのみ）。"""
        if self._status_ref is None:
            return {"connected": False, "device": DEVICE_NAME, "enabled": self._enabled}
        return {
            "connected": self._status_ref.get("connected", False),
            "device": DEVICE_NAME,
            "enabled": self._enabled,
        }

    def flush_queue(self):
        """キューに溜まった未送信コマンドをすべて破棄する。停止時に使用。"""
        if self._send_queue is None or self._loop is None:
            return
        try:
            while True:
                self._send_queue.get_nowait()
        except Exception:
            pass

    def send_velocity(self, omega_left_rad_s: float, omega_right_rad_s: float):
        """Send "L,R" string (rad/s) to AutoAttacker. Thread-safe."""
        if not self._enabled or self._send_queue is None or self._loop is None:
            return
        payload = f"{omega_left_rad_s:.4f},{omega_right_rad_s:.4f}"
        try:
            self._loop.call_soon_threadsafe(self._send_queue.put_nowait, payload)
        except Exception:
            pass

    def send_atack_command(self):
        """Send "s5" string to AutoAttacker. Thread-safe."""
        if not self._enabled or self._send_queue is None or self._loop is None:
            return
        payload = "s5"
        try:
            self._loop.call_soon_threadsafe(self._send_queue.put_nowait, payload)
        except Exception:
            pass

    def send_position_command(self, r_rotations: float, l_rotations: float, speed_rad_s: float):
        """Send "pr,l,s" string (rotations, speed) to AutoAttacker. Thread-safe."""
        if not self._enabled or self._send_queue is None or self._loop is None:
            return
        payload = f"p{r_rotations:.4f},{l_rotations:.4f},{speed_rad_s:.4f}"
        try:
            self._loop.call_soon_threadsafe(self._send_queue.put_nowait, payload)
        except Exception:
            pass
    def send_position_command_back(self):
        """Send "p-5,-5" string to AutoAttacker. Thread-safe."""
        if not self._enabled or self._send_queue is None or self._loop is None:
            return
        payload = "p-5,-5"
        try:
            self._loop.call_soon_threadsafe(self._send_queue.put_nowait, payload)
        except Exception:
            pass

    def set_enabled(self, enabled: bool):
        self._enabled = enabled
