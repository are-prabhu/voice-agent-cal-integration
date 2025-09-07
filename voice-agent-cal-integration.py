# agent_booking3.py — Voice-friendly booking with robust contact capture
# Python 3.8+ compatible

from dotenv import load_dotenv

import json
import os
import re
import uuid
from datetime import datetime, timedelta
from typing import Annotated, Optional, Any, List, Dict, Tuple
from zoneinfo import ZoneInfo

import aiohttp
from livekit import api
from livekit import agents
from livekit.agents import (
    function_tool,
    RunContext,
    AgentSession,
    Agent,
    RoomInputOptions,
)
from livekit.plugins import (
    openai,
    cartesia,
    deepgram,
    noise_cancellation,
    silero,
)
from livekit.plugins.turn_detector.english import EnglishModel

# ------------ Env & constants ------------
load_dotenv()

CAL_API_KEY = os.environ.get("CAL_API_KEY", "")
CAL_API_VERSION = os.environ.get("CAL_API_VERSION", "2024-08-13")
CAL_TIMEZONE = os.environ.get("CAL_TIMEZONE", "America/Toronto")
CAL_EVENT_TYPE_ID_FALLBACK = os.environ.get("CAL_EVENT_TYPE_ID")
CAL_DEFAULT_LENGTH_MIN = int(os.environ.get("CAL_DEFAULT_LENGTH_MIN", "60"))

# Prevent duplicate re-book within this window (seconds)
BOOKING_DEDUPE_SECONDS = int(os.environ.get("BOOKING_DEDUPE_SECONDS", "300"))  # 5 minutes

HEADERS_BASE: Dict[str, str] = {"Cal-Api-Version": CAL_API_VERSION} if CAL_API_VERSION else {}

# ------------ Helpers ------------
def _parse_int_or_none(value: Optional[str]) -> Optional[int]:
    if value is None or value == "":
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None

def _zoneinfo_or_utc(tz_name: str) -> ZoneInfo:
    try:
        return ZoneInfo(tz_name)
    except Exception:
        return ZoneInfo("UTC")

def _local_start_to_utc_iso(date_str: str, time_str: str, local_tz: str) -> str:
    """
    Convert local date (YYYY-MM-DD) and time (HH:MM) to UTC ISO-8601 with 'Z'.
    """
    naive = datetime.strptime(f"{date_str} {time_str}", "%Y-%m-%d %H:%M")
    local_dt = naive.replace(tzinfo=_zoneinfo_or_utc(local_tz))
    utc_dt = local_dt.astimezone(ZoneInfo("UTC"))
    return utc_dt.strftime("%Y-%m-%dT%H:%M:%SZ")

def _day_range_iso(date_str: str, local_tz: str) -> Tuple[str, str]:
    """
    Build an all-day [start, end) window in UTC ISO for the provided local date.
    """
    tz = _zoneinfo_or_utc(local_tz)
    start_local = datetime.strptime(date_str + " 00:00", "%Y-%m-%d %H:%M").replace(tzinfo=tz)
    end_local = start_local + timedelta(days=1)
    start_iso = start_local.astimezone(ZoneInfo("UTC")).strftime("%Y-%m-%dT%H:%M:%SZ")
    end_iso = end_local.astimezone(ZoneInfo("UTC")).strftime("%Y-%m-%dT%H:%M:%SZ")
    return start_iso, end_iso

def _debug_dump_request(
    method: str,
    url: str,
    params: Optional[Dict[str, Any]] = None,
    headers: Optional[Dict[str, str]] = None,
    json_body: Optional[Dict[str, Any]] = None,
):
    print(f"[CAL DEBUG] {method} {url}")
    if params:
        print(f"[CAL DEBUG] params: {params}")
    if json_body:
        print(f"[CAL DEBUG] json: {json.dumps(json_body, indent=2)}")
    if headers:
        safe_headers = dict(headers)
        if "Authorization" in safe_headers:
            safe_headers["Authorization"] = "***"
        print(f"[CAL DEBUG] headers: {safe_headers}")

def _unwrap_slots_container(resp_obj: Dict[str, Any]) -> Dict[str, Any]:
    """
    Accepts either top-level or data-wrapped v2 payload.
    Returns the dict that owns the 'slots' key.
    """
    if isinstance(resp_obj, dict) and "data" in resp_obj and isinstance(resp_obj["data"], dict):
        return resp_obj["data"]
    return resp_obj

def _collect_times_from_slots(resp_obj: Dict[str, Any], date_str: str, tz_name: str) -> List[str]:
    """
    Accepts:
      {"slots": {"YYYY-MM-DD":[{"time":"<ISO>"}...]}}
      or {"data": {"slots": {...}}}
    Returns list of "HH:MM" local times (FULL list, not truncated).
    """
    container = _unwrap_slots_container(resp_obj)
    slots_by_date = (container or {}).get("slots", {})
    date_slots = slots_by_date.get(date_str, [])

    tz = _zoneinfo_or_utc(tz_name)
    out: List[str] = []
    for slot in date_slots:
        ts = slot.get("time")
        if not ts:
            continue
        try:
            dt = datetime.fromisoformat(ts.replace("Z", "+00:00")).astimezone(tz)
            out.append(dt.strftime("%H:%M"))
        except Exception:
            out.append(ts)
    return out

def _has_slots_payload(d: Any) -> bool:
    return (
        isinstance(d, dict) and (
            ("slots" in d and isinstance(d["slots"], dict)) or
            ("data" in d and isinstance(d["data"], dict) and "slots" in d["data"])
        )
    )

def _stringify_metadata(md: Dict[str, Any]) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for k, v in (md or {}).items():
        if v is None or v == "":
            continue
        if isinstance(v, bool):
            out[k] = "true" if v else "false"
        elif isinstance(v, (dict, list)):
            out[k] = json.dumps(v, separators=(",", ":"))
        else:
            out[k] = str(v)
    return out

def _now_utc() -> datetime:
    return datetime.utcnow()

def _recent(ts: datetime, seconds: int) -> bool:
    try:
        return (_now_utc() - ts).total_seconds() <= seconds
    except Exception:
        return False

def _make_slot_key(event_type_id: int, start_iso_utc: str) -> str:
    return f"{event_type_id}|{start_iso_utc}"

def _make_idempotency_key(event_type_id: int, start_iso_utc: str, customer_email: str) -> str:
    """
    Deterministic UUIDv5 based on slot + normalized email.
    """
    email_norm = (customer_email or "").strip().lower()
    material = f"cal-booking|{event_type_id}|{start_iso_utc}|{email_norm}"
    return str(uuid.uuid5(uuid.NAMESPACE_URL, material))

# ---------- Contact parsing helpers ----------
EMAIL_RE = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}")
NAME_HINT_RE = re.compile(r"(?:my name is|it's|it is|i am|this is)\s+(.+)", re.IGNORECASE)

def _extract_email(text: str) -> Optional[str]:
    m = EMAIL_RE.search(text or "")
    return m.group(0) if m else None

def _normalize_phone(text: str, assume_country_code: str = "+1") -> Dict[str, Optional[str]]:
    """
    Extract digits and format NA numbers. Returns both e164 and display.
    """
    if not text:
        return {"raw": None, "digits": None, "display": None, "e164": None}

    digits = re.sub(r"\D", "", text)
    e164 = None
    display = None
    if len(digits) == 11 and digits.startswith("1"):
        e164 = f"+{digits}"
        display = f"{digits[1:4]}-{digits[4:7]}-{digits[7:11]}"
    elif len(digits) == 10:
        e164 = f"{assume_country_code}{digits}"
        display = f"{digits[0:3]}-{digits[3:6]}-{digits[6:10]}"
    elif len(digits) >= 12:
        # conservative: international, prepend + if missing
        e164 = f"+{digits}" if not text.strip().startswith("+") else f"+{digits.lstrip('0')}"
        display = e164
    else:
        # too short (e.g., 7 digits) — ask for clarification
        e164 = None
        display = digits if digits else None

    return {"raw": text, "digits": digits or None, "display": display, "e164": e164}

def _extract_name(text: str) -> Optional[str]:
    """
    Grab a name from phrases like 'my name is ...' or fallback to a single/two words if provided.
    """
    if not text:
        return None
    m = NAME_HINT_RE.search(text.strip())
    if m:
        name = m.group(1).strip().strip(".")
        # keep it short (1–3 tokens)
        parts = [p for p in re.split(r"\s+", name) if p]
        if 1 <= len(parts) <= 3:
            return " ".join(p.capitalize() for p in parts)
        return " ".join(p.capitalize() for p in parts[:3])

    # fallback: if the utterance is just a short token like "Bravo"
    tokens = [t for t in re.split(r"\s+", text.strip().strip(".")) if t]
    if 1 <= len(tokens) <= 3 and EMAIL_RE.search(text) is None and not re.search(r"\d", text):
        return " ".join(t.capitalize() for t in tokens)
    return None

# ------------ Assistant ------------
class Assistant(Agent):
    def __init__(self) -> None:
        super().__init__(
            instructions=f"""You are a friendly appointment scheduler.

VOICE BEST PRACTICES:
- Users often speak in fragments (“437… 777… 8972”).
- After the user says ANY contact info (name, email, or phone), CALL the appropriate tool:
  - set_name(name)
  - set_email(email)
  - set_phone(phone)
  Then call get_contact_state() and confirm back what you have. Ask for exactly ONE missing item.
- DO NOT call book_appointment until get_contact_state().missing is empty AND the user clearly confirms.

AVAILABILITY FLOW:
1) Ask service and date/time.
2) Use check_availability(date, event_type_id) to see slots.
3) Offer a short list of times and confirm one.
4) Collect contact details via set_* tools, confirm back, then book_appointment.

BOOKING GUARDS:
- The booking tool prevents duplicate posts and uses an idempotency key.
- If the time becomes unavailable, present alternatives returned by the tool.

Keep responses short and conversational. Ask one thing at a time.

Today is {datetime.now().strftime('%Y-%m-%d')}. Time zone: {CAL_TIMEZONE}.
""")
        self._user_info: Optional[dict] = None  # Cache user info for Cal calls

        # Cache to prevent duplicate booking attempts for the same slot that already succeeded recently.
        # Maps slot_key (eventTypeId|start_iso_utc) -> {"ts": datetime, "booking_id": str, "result": dict}
        self._slot_success_cache: Dict[str, Dict[str, Any]] = {}

        # Contact state (per session)
        self._contact: Dict[str, Optional[str]] = {"name": None, "email": None, "phone": None}

    # ---------- Helper Methods ----------
    async def _get_user_info(self) -> Optional[dict]:
        """
        Get user information (cached). Some endpoints accept userId/username to scope availability.
        """
        if self._user_info:
            return self._user_info

        url = f"https://api.cal.com/v1/me?apiKey={CAL_API_KEY}"
        try:
            async with aiohttp.ClientSession() as session:
                _debug_dump_request("GET", url, headers=HEADERS_BASE)
                async with session.get(url, headers=HEADERS_BASE) as resp:
                    text = await resp.text()
                    print(f"[CAL DEBUG] /v1/me status={resp.status}")
                    if text:
                        print(f"[CAL DEBUG] /v1/me text (trunc): {text[:600]}")
                    if resp.status == 200:
                        data = await resp.json()
                        self._user_info = data.get("user", {}) or data
                        return self._user_info
                    return None
        except Exception as e:
            print(f"[CAL ERROR] _get_user_info exception: {e}")
            return None

    # ---------- Contact state tools ----------
    def _contact_state(self) -> Dict[str, Any]:
        missing = [k for k, v in self._contact.items() if not v]
        return {
            "status": "ok",
            "name": self._contact.get("name"),
            "email": self._contact.get("email"),
            "phone": self._contact.get("phone"),
            "missing": missing,
            "ready": len(missing) == 0
        }

    @function_tool()
    async def clear_contact_state(self, context: RunContext) -> str:
        """Clear all captured contact fields (name, email, phone). Use if the caller wants to start over."""
        self._contact = {"name": None, "email": None, "phone": None}
        return json.dumps(self._contact_state())

    @function_tool()
    async def get_contact_state(self, context: RunContext) -> str:
        """Return the currently captured contact fields and what is still missing."""
        return json.dumps(self._contact_state())

    @function_tool()
    async def set_name(self, context: RunContext, name: Annotated[str, "Customer name, freeform"]) -> str:
        """Set/normalize the customer's name. Call this whenever the user states their name."""
        name = name or ""
        candidate = _extract_name(name) or name.strip().strip(".")
        if candidate:
            # cap to 3 tokens for safety
            tokens = [t for t in re.split(r"\s+", candidate) if t]
            candidate = " ".join(t.capitalize() for t in tokens[:3])
            self._contact["name"] = candidate
        return json.dumps(self._contact_state())

    @function_tool()
    async def set_email(self, context: RunContext, email: Annotated[str, "Customer email, freeform"]) -> str:
        """Set/normalize the customer's email. Extracts emails from choppy phrases."""
        email = email or ""
        found = _extract_email(email)
        if found:
            self._contact["email"] = found
        return json.dumps(self._contact_state())

    @function_tool()
    async def set_phone(self, context: RunContext, phone: Annotated[str, "Customer phone (digits, punctuation ok)"]) -> str:
        """Set/normalize the customer's phone number. Accepts '437... 777-8972' style speech fragments."""
        phone = phone or ""
        parsed = _normalize_phone(phone, assume_country_code="+1")
        # If we managed to get an E.164 or a 10+ digits number, accept
        if parsed.get("e164"):
            self._contact["phone"] = parsed["display"] or parsed["e164"]
        elif parsed.get("digits") and len(parsed["digits"]) >= 10:
            # fallback: store digits formatted as display
            ds = parsed["digits"]
            self._contact["phone"] = f"{ds[0:3]}-{ds[3:6]}-{ds[6:10]}"
        # else keep asking; state will show 'phone' missing
        return json.dumps(self._contact_state())

    # ---------- Utilities ----------
    @function_tool()
    async def get_current_date_info(
        self,
        context: RunContext,
    ) -> str:
        """Get current date/time info to help with scheduling."""
        now = datetime.now(_zoneinfo_or_utc(CAL_TIMEZONE))
        tomorrow = now + timedelta(days=1)
        return json.dumps({
            "current_date": now.strftime('%Y-%m-%d'),
            "current_time": now.strftime('%H:%M'),
            "tomorrow_date": tomorrow.strftime('%Y-%m-%d'),
            "day_of_week_today": now.strftime('%A'),
            "day_of_week_tomorrow": tomorrow.strftime('%A'),
            "time_zone": CAL_TIMEZONE,
        })

    # ---------- Availability (v2 GET /slots/available preferred, then v1 /slots) ----------
    @function_tool()
    async def check_availability(
        self,
        context: RunContext,
        date: Annotated[str, "Date in YYYY-MM-DD format (local business date)"],
        event_type_id: Annotated[Optional[int], "Cal.com event type ID"] = None,
    ) -> str:
        """
        Check available slots for a given date.
        Strategy:
        1) Try v2 /slots/available (GET)
        2) Fallback to v1 /slots (GET)
        """
        etid = event_type_id or _parse_int_or_none(CAL_EVENT_TYPE_ID_FALLBACK)
        if etid is None:
            return json.dumps({
                "status": "error",
                "error_type": "missing_service_type",
                "message": "Event type ID required (set CAL_EVENT_TYPE_ID or pass event_type_id)."
            })

        # Optional user identity (some org setups require this)
        user_info = await self._get_user_info()
        user_id = None
        username = None
        if user_info:
            raw_uid = user_info.get("id")
            try:
                user_id = int(raw_uid) if raw_uid is not None else None
            except (TypeError, ValueError):
                user_id = None
            username = user_info.get("username") or user_info.get("name")

        start_iso, end_iso = _day_range_iso(date, CAL_TIMEZONE)

        async def try_get(session, url, params=None, label=""):
            _debug_dump_request("GET", url, params=params, headers=HEADERS_BASE)
            async with session.get(url, params=params, headers=HEADERS_BASE) as resp:
                text = await resp.text()
                print(f"[CAL DEBUG] {label} status={resp.status}")
                if text:
                    print(f"[CAL DEBUG] {label} text (trunc): {text[:800]}")
                if resp.status == 200:
                    try:
                        return await resp.json()
                    except Exception:
                        return {"_raw_text": text}
                return None

        try:
            async with aiohttp.ClientSession() as session:
                # ---------- v2 /slots/available (GET) ----------
                v2_avail_get = "https://api.cal.com/v2/slots/available"
                params_v2_avail: Dict[str, Any] = {
                    "apiKey": CAL_API_KEY,
                    "eventTypeId": etid,
                    "startTime": start_iso,
                    "endTime": end_iso,
                    "timeZone": CAL_TIMEZONE,
                }
                if user_id is not None:
                    params_v2_avail["userId"] = user_id
                elif username:
                    params_v2_avail["username"] = username

                data = await try_get(session, v2_avail_get, params=params_v2_avail, label="/v2/slots/available")
                if data and _has_slots_payload(data):
                    times_local = _collect_times_from_slots(data, date, CAL_TIMEZONE)
                    return json.dumps({
                        "status": "success",
                        "api_version": "v2",
                        "endpoint": "/v2/slots/available (GET)",
                        "date": date,
                        "available_slots": times_local,
                        "count": len(times_local),
                        "window_start": start_iso,
                        "window_end": end_iso,
                    })

                # ---------- v1 /slots (GET) ----------
                v1_slots = "https://api.cal.com/v1/slots"
                params_v1_slots: Dict[str, Any] = {
                    "apiKey": CAL_API_KEY,
                    "eventTypeId": etid,
                    "startTime": start_iso,
                    "endTime": end_iso,
                    "timeZone": CAL_TIMEZONE,
                }
                if user_id is not None:
                    params_v1_slots["userId"] = user_id
                elif username:
                    params_v1_slots["username"] = username

                data = await try_get(session, v1_slots, params=params_v1_slots, label="/v1/slots")
                if data and _has_slots_payload(data):
                    times_local = _collect_times_from_slots(data, date, CAL_TIMEZONE)
                    return json.dumps({
                        "status": "success",
                        "api_version": "v1",
                        "endpoint": "/v1/slots (GET)",
                        "date": date,
                        "available_slots": times_local,
                        "count": len(times_local),
                        "window_start": start_iso,
                        "window_end": end_iso,
                    })

                # If we got here, no endpoint yielded slots
                return json.dumps({
                    "status": "error",
                    "error_type": "no_slots_found",
                    "message": "No slots returned from v2/v1 endpoints. Check schedule, event type hours, or weekday.",
                    "date": date,
                    "checks": ["v2/slots/available GET", "v1/slots GET"],
                })

        except Exception as e:
            return json.dumps({
                "status": "error",
                "error_type": "system_error",
                "message": str(e),
            })

    # ---------- Create booking (v1 /bookings) ----------
    @function_tool()
    async def book_appointment(
        self,
        context: RunContext,
        customer_name: Annotated[str, "Customer full name"],
        customer_email: Annotated[str, "Customer email"],
        customer_phone: Annotated[str, "Customer phone number"],
        appointment_date: Annotated[str, "Date (YYYY-MM-DD) in business local time"],
        appointment_time: Annotated[str, "Time (HH:MM 24h) in business local time"],
        service_notes: Annotated[str, "Notes for the service"] = "",
        event_type_id: Annotated[Optional[int], "Cal.com event type ID"] = None,
        length_minutes: Annotated[Optional[int], "Override duration in minutes"] = None,
    ) -> str:
        """
        Create a booking (using v1 /bookings).
        - Prevents duplicate POSTs for same eventTypeId+start time within a short window.
        - Adds idempotencyKey so server dedupes too.
        - Pre-verifies selected time using v2 availability for the day.
        """
        etid = event_type_id or _parse_int_or_none(CAL_EVENT_TYPE_ID_FALLBACK)
        if etid is None:
            return json.dumps({
                "status": "error",
                "error_type": "missing_service_type",
                "message": "Event type ID required."
            })

        # Normalize contact one more time (safety)
        name = (customer_name or "").strip()
        email = _extract_email(customer_email or "") or (customer_email or "").strip()
        phone_info = _normalize_phone(customer_phone or "", assume_country_code="+1")
        phone_for_api = phone_info.get("display") or phone_info.get("e164") or (customer_phone or "").strip()

        # Slot key
        start_iso_utc = _local_start_to_utc_iso(appointment_date, appointment_time, CAL_TIMEZONE)
        slot_key = _make_slot_key(etid, start_iso_utc)

        # ---- Client-side duplicate guard
        prior = self._slot_success_cache.get(slot_key)
        if prior and _recent(prior.get("ts"), BOOKING_DEDUPE_SECONDS):
            return json.dumps({
                "status": "duplicate_booking_prevented",
                "message": "This slot was just booked successfully; skipping duplicate submission.",
                "existing_booking_id": prior.get("booking_id"),
                "existing": prior.get("result"),
                "slot_key": slot_key,
                "dedupe_window_seconds": BOOKING_DEDUPE_SECONDS,
            })

        # For pre-verification we may need identity (same as availability)
        user_info = await self._get_user_info()
        user_id = None
        username = None
        if user_info:
            raw_uid = user_info.get("id")
            try:
                user_id = int(raw_uid) if raw_uid is not None else None
            except (TypeError, ValueError):
                user_id = None
            username = user_info.get("username") or user_info.get("name")

        url = "https://api.cal.com/v1/bookings"
        base_body: Dict[str, Any] = {
            "eventTypeId": etid,
            "start": start_iso_utc,
            "timeZone": CAL_TIMEZONE,
            "language": "en",
            "responses": {
                "name": name,
                "email": email,
                "notes": service_notes or "Scheduled via voice AI",
                "phone": phone_for_api,
            },
            # metadata must be strings
            "metadata": _stringify_metadata({
                "voice_ai": True,
                "service_notes": service_notes,
            }),
            # server-side dedupe
            "idempotencyKey": _make_idempotency_key(etid, start_iso_utc, email or ""),
        }
        if not base_body["metadata"]:
            base_body.pop("metadata", None)

        params = {"apiKey": CAL_API_KEY}

        async def _post_once(session: aiohttp.ClientSession, body: Dict[str, Any]) -> Tuple[int, str, Optional[dict]]:
            _debug_dump_request("POST", url, params=params, headers=HEADERS_BASE, json_body=body)
            async with session.post(url, json=body, params=params, headers=HEADERS_BASE) as resp:
                text = await resp.text()
                print(f"[CAL DEBUG] /v1/bookings status={resp.status}")
                if text:
                    print(f"[CAL DEBUG] /v1/bookings text (trunc): {text[:800]}")
                data = None
                if resp.status in (200, 201):
                    try:
                        data = await resp.json()
                    except Exception:
                        pass
                return resp.status, text, data

        async def _fetch_day_availability(session: aiohttp.ClientSession, date_str: str) -> List[str]:
            start_iso, end_iso = _day_range_iso(date_str, CAL_TIMEZONE)
            v2_avail_get = "https://api.cal.com/v2/slots/available"
            params_v2: Dict[str, Any] = {
                "apiKey": CAL_API_KEY,
                "eventTypeId": etid,
                "startTime": start_iso,
                "endTime": end_iso,
                "timeZone": CAL_TIMEZONE,
            }
            if user_id is not None:
                params_v2["userId"] = user_id
            elif username:
                params_v2["username"] = username

            _debug_dump_request("GET", v2_avail_get, params=params_v2, headers=HEADERS_BASE)
            async with session.get(v2_avail_get, params=params_v2, headers=HEADERS_BASE) as resp:
                text = await resp.text()
                print(f"[CAL DEBUG] preverify /v2/slots/available status={resp.status}")
                if text:
                    print(f"[CAL DEBUG] preverify text (trunc): {text[:800]}")
                if resp.status == 200:
                    try:
                        data = await resp.json()
                    except Exception:
                        return []
                    if _has_slots_payload(data):
                        return _collect_times_from_slots(data, date_str, CAL_TIMEZONE)
            return []

        try:
            async with aiohttp.ClientSession() as session:
                # --- pre-verify chosen time is still available for that day
                day_slots = await _fetch_day_availability(session, appointment_date)
                if day_slots and appointment_time not in day_slots:
                    return json.dumps({
                        "status": "error",
                        "error_type": "slot_unavailable_now",
                        "message": f"Selected time {appointment_time} on {appointment_date} is no longer available.",
                        "alternatives": day_slots[:10],
                        "date": appointment_date,
                    })

                # --- try booking
                status, text, data = await _post_once(session, base_body)

                if status in (200, 201) and data is not None:
                    booking = data.get("booking", data)
                    booking_id = booking.get("id") or booking.get("uid")

                    # cache success to block duplicate re-submits for same slot
                    self._slot_success_cache[slot_key] = {
                        "ts": _now_utc(),
                        "booking_id": booking_id,
                        "result": booking,
                    }

                    return json.dumps({
                        "status": "success",
                        "booking_id": booking_id,
                        "start_utc": start_iso_utc,
                        "customer_name": name,
                        "customer_email": email,
                        "customer_phone": phone_for_api,
                        "service_notes": service_notes,
                        "raw": booking
                    })

                # If metadata type was the problem, retry once without metadata
                if status == 400 and text and "invalid_type" in text and "metadata" in text:
                    print("[CAL DEBUG] Retrying without metadata due to metadata type error")
                    body_no_md = dict(base_body)
                    body_no_md.pop("metadata", None)
                    status2, text2, data2 = await _post_once(session, body_no_md)
                    if status2 in (200, 201) and data2 is not None:
                        booking = data2.get("booking", data2)
                        booking_id = booking.get("id") or booking.get("uid")

                        self._slot_success_cache[slot_key] = {
                            "ts": _now_utc(),
                            "booking_id": booking_id,
                            "result": booking,
                        }

                        return json.dumps({
                            "status": "success",
                            "booking_id": booking_id,
                            "start_utc": start_iso_utc,
                            "customer_name": name,
                            "customer_email": email,
                            "customer_phone": phone_for_api,
                            "service_notes": service_notes,
                            "raw": booking,
                            "note": "Booked after removing metadata (server rejected metadata types).",
                        })

                # If slot was taken between check and POST
                if status == 400 and text and "no_available_users_found_error" in text:
                    fresh = await _fetch_day_availability(session, appointment_date)
                    return json.dumps({
                        "status": "error",
                        "error_type": "no_available_users_found_error",
                        "message": "Time became unavailable. Please pick another.",
                        "alternatives": fresh[:10] if fresh else [],
                        "date": appointment_date,
                    })

                return json.dumps({
                    "status": "error",
                    "error_type": "booking_failed",
                    "status_code": status,
                    "details": text[:1000] if text else None,
                    "request": base_body,
                })
        except Exception as e:
            return json.dumps({
                "status": "error",
                "error_type": "system_error",
                "message": str(e),
            })

    # ---------- Cancel booking (v1 /bookings/{id}/cancel) ----------
    @function_tool()
    async def cancel_appointment(
        self,
        context: RunContext,
        booking_id: Annotated[str, "The booking ID returned at creation time"],
        reason: Annotated[str, "Reason for cancellation"] = "Customer requested cancellation via phone",
    ) -> str:
        url = f"https://api.cal.com/v1/bookings/{booking_id}/cancel"
        params = {"apiKey": CAL_API_KEY}
        body = {"reason": reason}

        try:
            async with aiohttp.ClientSession() as session:
                _debug_dump_request("DELETE", url, params=params, headers=HEADERS_BASE, json_body=body)
                async with session.delete(url, params=params, json=body, headers=HEADERS_BASE) as resp:
                    text = await resp.text()
                    print(f"[CAL DEBUG] cancel status={resp.status}")
                    if text:
                        print(f"[CAL DEBUG] cancel text (trunc): {text[:600]}")
                    if resp.status == 200:
                        data = await resp.json()
                        return json.dumps({
                            "status": "success",
                            "booking_id": booking_id,
                            "raw": data
                        })
                    return json.dumps({
                        "status": "error",
                        "error_type": "cancellation_failed",
                        "status_code": resp.status,
                        "details": text[:1000] if text else None
                    })
        except Exception as e:
            return json.dumps({
                "status": "error",
                "error_type": "system_error",
                "message": str(e),
            })

    # ---------- Reschedule booking (simple: cancel + rebook) ----------
    @function_tool()
    async def reschedule_appointment(
        self,
        context: RunContext,
        booking_id: Annotated[str, "The booking ID to reschedule"],
        new_date: Annotated[str, "New date (YYYY-MM-DD) in local time"],
        new_time: Annotated[str, "New time (HH:MM 24h) in local time"],
        customer_name: Annotated[str, "Customer full name"],
        customer_email: Annotated[str, "Customer email"],
        customer_phone: Annotated[str, "Customer phone number"] = "",
        service_notes: Annotated[str, "Notes for the service"] = "",
        event_type_id: Annotated[Optional[int], "Cal.com event type ID"] = None,
    ) -> str:
        cancel_result = await self.cancel_appointment(
            context,
            booking_id,
            "Rescheduled via voice AI"
        )
        cancel_data = json.loads(cancel_result)
        if cancel_data.get("status") != "success":
            return json.dumps({
                "status": "error",
                "error_type": "reschedule_failed",
                "message": "Failed to cancel original booking",
                "cancel_details": cancel_data
            })

        book_result = await self.book_appointment(
            context,
            customer_name,
            customer_email,
            customer_phone,
            new_date,
            new_time,
            service_notes,
            event_type_id
        )
        book_data = json.loads(book_result)
        if book_data.get("status") == "success":
            return json.dumps({
                "status": "success",
                "action": "rescheduled",
                "old_booking_id": booking_id,
                "new_booking_id": book_data.get("booking_id"),
                "new_date": new_date,
                "new_time": new_time,
                "raw": book_data
            })
        else:
            return json.dumps({
                "status": "error",
                "error_type": "reschedule_failed",
                "message": "Cancelled original but failed to create new booking",
                "cancel_result": cancel_data,
                "book_result": book_data
            })

    # ---------- List event types (v1 /event-types) ----------
    @function_tool()
    async def list_event_types(
        self,
        context: RunContext,
    ) -> str:
        url = f"https://api.cal.com/v1/event-types?apiKey={CAL_API_KEY}"

        try:
            async with aiohttp.ClientSession() as session:
                _debug_dump_request("GET", url, headers=HEADERS_BASE)
                async with session.get(url, headers=HEADERS_BASE) as resp:
                    text = await resp.text()
                    print(f"[CAL DEBUG] /v1/event-types status={resp.status}")
                    if text:
                        print(f"[CAL DEBUG] /v1/event-types text (trunc): {text[:800]}")
                    if resp.status == 200:
                        data = await resp.json()
                        return json.dumps({"status": "success", "data": data})
                    return json.dumps({
                        "status": "error",
                        "error_type": "api_error",
                        "status_code": resp.status,
                        "details": text[:1000] if text else None
                    })
        except Exception as e:
            return json.dumps({
                "status": "error",
                "error_type": "system_error",
                "message": str(e),
            })

    # ---------- List bookings (v1 /bookings GET) ----------
    @function_tool()
    async def list_bookings(
        self,
        context: RunContext,
        date_from: Annotated[Optional[str], "Filter from date (YYYY-MM-DD)"] = None,
        date_to: Annotated[Optional[str], "Filter to date (YYYY-MM-DD)"] = None,
    ) -> str:
        url = "https://api.cal.com/v1/bookings"
        params: Dict[str, Any] = {"apiKey": CAL_API_KEY}
        if date_from:
            params["dateFrom"] = date_from
        if date_to:
            params["dateTo"] = date_to

        try:
            async with aiohttp.ClientSession() as session:
                _debug_dump_request("GET", url, params=params, headers=HEADERS_BASE)
                async with session.get(url, params=params, headers=HEADERS_BASE) as resp:
                    text = await resp.text()
                    print(f"[CAL DEBUG] /v1/bookings status={resp.status}")
                    if text:
                        print(f"[CAL DEBUG] /v1/bookings text (trunc): {text[:800]}")
                    if resp.status == 200:
                        data = await resp.json()
                        return json.dumps({"status": "success", "data": data})
                    return json.dumps({
                        "status": "error",
                        "error_type": "api_error",
                        "status_code": resp.status,
                        "details": text[:1000] if text else None
                    })
        except Exception as e:
            return json.dumps({
                "status": "error",
                "error_type": "system_error",
                "message": str(e),
            })

    # ---------- Get booking by ID (v1 /bookings/{id}) ----------
    @function_tool()
    async def get_booking_by_id(
        self,
        context: RunContext,
        booking_id: Annotated[str, "Booking ID to retrieve"],
    ) -> str:
        url = f"https://api.cal.com/v1/bookings/{booking_id}"
        params = {"apiKey": CAL_API_KEY}

        try:
            async with aiohttp.ClientSession() as session:
                _debug_dump_request("GET", url, params=params, headers=HEADERS_BASE)
                async with session.get(url, params=params, headers=HEADERS_BASE) as resp:
                    text = await resp.text()
                    print(f"[CAL DEBUG] /v1/bookings/{{id}} status={resp.status}")
                    if text:
                        print(f"[CAL DEBUG] /v1/bookings/{{id}} text (trunc): {text[:800]}")
                    if resp.status == 200:
                        data = await resp.json()
                        return json.dumps({"status": "success", "data": data})
                    return json.dumps({
                        "status": "error",
                        "error_type": "api_error",
                        "status_code": resp.status,
                        "details": text[:1000] if text else None
                    })
        except Exception as e:
            return json.dumps({
                "status": "error",
                "error_type": "system_error",
                "message": str(e),
            })


# ------------ LiveKit entrypoint ------------
async def entrypoint(ctx: agents.JobContext):
    # Connect to the room
    await ctx.connect()

    # Optional: start audio-only egress
    try:
        lkapi = api.LiveKitAPI()
        req = api.RoomCompositeEgressRequest(
            room_name=ctx.room.name,
            audio_only=True,
            file_outputs=[
                api.EncodedFileOutput(
                    file_type=api.EncodedFileType.OGG,
                    filepath=f"{ctx.room.name}.ogg",
                    s3=api.S3Upload(
                        access_key=os.environ.get("AWS_S3_ACCESS_KEY"),
                        secret=os.environ.get("AWS_S3_SECRET_KEY"),
                        region=os.environ.get("AWS_S3_REGION", "us-east-1"),
                        bucket=os.environ.get("AWS_S3_BUCKET", "livekit-calls"),
                    ),
                )
            ],
        )
        print("Starting room egress...")
        egress_info = await lkapi.egress.start_room_composite_egress(req)
        await lkapi.aclose()
        egress_id = getattr(egress_info, "egress_id", None) or getattr(egress_info, "egressId", None)
        print(f"Egress started successfully. Egress ID: {egress_id}")
    except Exception as e:
        print(f"Error starting egress: {e}")

    # Outbound SIP call if provided via job metadata
    phone_number = None
    if ctx.job.metadata:
        try:
            metadata = json.loads(ctx.job.metadata)
            phone_number = metadata.get("phone_number")
        except json.JSONDecodeError:
            print("Error: Invalid JSON in job metadata")

    if phone_number:
        print(f"Attempting outbound call: {phone_number}")
        try:
            await ctx.api.sip.create_sip_participant(api.CreateSIPParticipantRequest(
                room_name=ctx.room.name,
                sip_trunk_id=os.environ.get("LIVEKIT_SIP_TRUNK_ID", "ST_sUoRY2dAX8g5"),
                sip_call_to=phone_number,
                participant_identity=phone_number,
                wait_until_answered=True,
            ))
            print(f"Call to {phone_number} was answered.")
        except api.TwirpError as e:
            print(f"Error creating SIP participant: {e.message}")
            await ctx.shutdown()
            return

    # Configure agent session (plugins)
    session = AgentSession(
        stt=cartesia.STT(model="ink-whisper"),
        llm=openai.LLM(model="gpt-4o-mini"),
        tts=deepgram.TTS(model="aura-asteria-en"),
        vad=silero.VAD.load(),
        turn_detection=EnglishModel(),
    )

    # Start session
    await session.start(
        room=ctx.room,
        agent=Assistant(),
        room_input_options=RoomInputOptions(
            noise_cancellation=noise_cancellation.BVCTelephony(),
            # close_on_disconnect=False,  # uncomment if you want to keep session alive
        ),
    )

    # If inbound call, greet proactively
    if not phone_number:
        await session.generate_reply(
            instructions="Greet the caller warmly and professionally. Ask what service and when they’d like to come in."
        )


# ------------ Main ------------
if __name__ == "__main__":
    agents.cli.run_app(agents.WorkerOptions(
        entrypoint_fnc=entrypoint,
        agent_name="livekit-tutorial-hugo"
    ))

