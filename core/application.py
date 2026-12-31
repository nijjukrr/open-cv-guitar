"""Main Air Guitar Studio orchestrator with safe lifecycle and cleanup."""

from __future__ import annotations

import os
import time
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from audio.audio_engine import AudioEngine
from core.configuration import CYAN, GOLD, INST_COLORS, INSTRUMENT_MODES, WHITE, StudioConfig
from graphics.fx import ParticleSystem, draw_arc_reticle, draw_drum_pads, draw_string, get_drum_pads
from graphics.hud import SIGNS, apply_bloom, draw_hud, hud_card_rects
from music.recording import LoopEngine
from music.scales import SCALES, note_index_for_length, safe_scale_note
from vision.geometry import crosses, dist, intersection_point
from vision.gesture_recognition import LandmarkSmoother, SignTracker, detect_sign


class AirGuitarStudio:
    """Modular, testable controller for the Iron Man Air Guitar Studio."""

    def __init__(self, config: Optional[StudioConfig] = None) -> None:
        self.cfg = config or StudioConfig()
        self.audio = AudioEngine(self.cfg)
        self.fx = ParticleSystem(max_particles=self.cfg.max_particles)
        self.loop = LoopEngine(
            max_events=self.cfg.max_loop_events,
            min_duration_s=self.cfg.min_loop_duration_s,
        )
        self.smoother = LandmarkSmoother(base_alpha=self.cfg.landmark_smooth_alpha)
        self.sign_tracker = SignTracker(confirm_frames=self.cfg.gesture_confirm_frames)

        self.dark_mode: bool = False
        self.show_hud: bool = True
        self.drums_on: bool = True
        self.scale_idx: int = 0
        self.inst_mode_idx: int = 0
        self.should_quit: bool = False

        self.strings: List[dict] = []
        self._next_string_id: int = 1
        self.drawing: Dict[str, Optional[Tuple[int, int]]] = {}
        self.last_pinch: Dict[str, Tuple[int, int]] = {}
        self.prev_tip: Dict[Tuple[str, int], Tuple[int, int]] = {}
        self.drum_last: Dict[str, float] = {}

        self.status_msg: str = "AIR GUITAR STUDIO READY"
        self.status_until: float = 0.0
        self.fps_smooth: float = 30.0

    @property
    def scale_name(self) -> str:
        return SCALES[self.scale_idx][0]

    @property
    def scale_notes(self) -> Tuple[int, ...]:
        return SCALES[self.scale_idx][1]

    @property
    def inst_mode(self) -> str:
        return INSTRUMENT_MODES[self.inst_mode_idx]

    def instrument_for_hand(self, hand_label: str) -> str:
        mode = self.inst_mode
        if mode == "DUAL":
            return "GUITAR" if hand_label.startswith("Left") else "SYNTH"
        return mode

    def toast(self, msg: str, now: float, dur: float = 1.4) -> None:
        self.status_msg = msg
        self.status_until = now + dur

    def add_string(self, start: Tuple[int, int], end: Tuple[int, int], inst: str = "GUITAR") -> Optional[dict]:
        length = dist(start, end)
        if length < self.cfg.min_string_length_px:
            return None
        s = {
            "id": self._next_string_id,
            "a": (int(start[0]), int(start[1])),
            "b": (int(end[0]), int(end[1])),
            "length": length,
            "note": note_index_for_length(length, self.scale_notes),
            "last": -10.0,
            "last_inst": inst,
            "last_vel": 1.0,
        }
        self._next_string_id += 1
        self.strings.append(s)
        self.fx.spawn_sparks(end[0], end[1], GOLD, count=10, speed=0.6)
        return s

    def find_string_by_id(self, string_id: int) -> Optional[dict]:
        for s in self.strings:
            if s["id"] == string_id:
                return s
        return None

    def trigger_string(
        self,
        s: dict,
        hit_pt: Tuple[int, int],
        inst: str,
        vel: float,
        now: float,
        pan: float = 0.0,
        record: bool = True,
    ) -> None:
        midi = safe_scale_note(self.scale_notes, s["note"])
        s["last"] = now
        s["last_inst"] = inst
        s["last_vel"] = vel
        col = INST_COLORS.get(inst, CYAN)
        self.audio.play_note(inst, midi, velocity=vel, pan=pan)
        self.fx.spawn_sparks(hit_pt[0], hit_pt[1], col, count=int(12 + 10 * vel), speed=0.8 + 0.5 * vel)
        self.fx.spawn_ring(hit_pt[0], hit_pt[1], col, max_r=int(46 + 28 * vel))
        if record:
            self.loop.record_note(now, midi, inst, vel, hit_pt, s["id"], pan=pan)

    def trigger_drum(self, pad: dict, now: float, vel: float = 1.0, record: bool = True) -> None:
        self.drum_last[pad["key"]] = now
        self.audio.play_drum(pad["key"], velocity=vel)
        self.fx.spawn_sparks(pad["cx"], pad["cy"], pad["color"], count=16, speed=1.05)
        self.fx.spawn_ring(pad["cx"], pad["cy"], pad["color"], max_r=pad["r"] + 38)
        if record:
            self.loop.record_drum(now, pad["key"], vel=vel)

    def apply_action(self, action: str, now: float) -> None:
        if action == "CLEAR":
            self.strings.clear()
            self.toast("CLEARED ALL STRINGS", now)
        elif action == "UNDO":
            if self.strings:
                self.strings.pop()
                self.toast("UNDID LAST STRING", now)
            else:
                self.toast("NO STRINGS TO UNDO", now)
        elif action == "DARK":
            self.dark_mode = not self.dark_mode
            self.toast(f"DARK MODE {'ON' if self.dark_mode else 'OFF'}", now)
        elif action == "SCALE":
            self.scale_idx = (self.scale_idx + 1) % len(SCALES)
            for s in self.strings:
                s["note"] = note_index_for_length(s["length"], self.scale_notes)
            self.toast(f"SCALE: {self.scale_name}", now)
        elif action == "MUTE":
            muted = self.audio.toggle_mute()
            self.toast("AUDIO MUTED" if muted else "AUDIO ON", now)
        elif action == "HUD":
            self.show_hud = not self.show_hud
            self.toast(f"HUD {'ON' if self.show_hud else 'OFF'}", now)
        elif action == "DRUMS":
            self.drums_on = not self.drums_on
            self.toast(f"AIR DRUMS {'ON' if self.drums_on else 'OFF'}", now)
        elif action == "INST":
            self.inst_mode_idx = (self.inst_mode_idx + 1) % len(INSTRUMENT_MODES)
            mode = self.inst_mode
            label = "DUAL (L:GUITAR / R:SYNTH)" if mode == "DUAL" else mode
            self.toast(f"INSTRUMENT: {label}", now)
        elif action == "LOOP":
            self.toast(self.loop.cycle(now), now)
        elif action == "CLEAR_LOOP":
            self.loop.clear()
            self.toast("LOOP CLEARED", now)
        elif action == "QUIT":
            self.toast("QUITTING...", now)
            self.should_quit = True

    def handle_key(self, key: int, now: float) -> None:
        keymap = {
            ord("q"): "QUIT",
            27: "QUIT",
            ord("c"): "CLEAR",
            ord("u"): "UNDO",
            ord("b"): "DARK",
            ord("s"): "SCALE",
            ord("m"): "MUTE",
            ord("h"): "HUD",
            ord("d"): "DRUMS",
            ord("i"): "INST",
            ord("r"): "LOOP",
            ord("x"): "CLEAR_LOOP",
        }
        action = keymap.get(key)
        if action:
            self.apply_action(action, now)

    def process_frame(
        self,
        frame: np.ndarray,
        hands_data: List[Tuple[str, List[Tuple[int, int]]]],
        now: float,
        dt: float,
    ) -> np.ndarray:
        """Process one BGR frame + detected hands into an annotated rendered frame."""
        self.fps_smooth = 0.88 * self.fps_smooth + 0.12 * (1.0 / max(1e-3, dt))
        h, w = frame.shape[:2]
        pads = get_drum_pads(w, h) if self.drums_on else []

        work = (frame * 0.40).astype(np.uint8) if self.dark_mode else frame
        glow = np.zeros_like(work)

        # Loop scheduler playback (zero-drift monotonic clock)
        due_events, loop_prog = self.loop.poll_due(now)
        for ev in due_events:
            if ev.event_type == "note":
                target = self.find_string_by_id(ev.string_id)
                if target is not None:
                    self.trigger_string(target, ev.pt, ev.inst, ev.vel, now, pan=ev.pan, record=False)
                else:
                    # String was deleted/cleared — still play the recorded pitch & sparks safely
                    self.audio.play_note(ev.inst, ev.midi, velocity=ev.vel, pan=ev.pan)
                    self.fx.spawn_sparks(ev.pt[0], ev.pt[1], INST_COLORS.get(ev.inst, CYAN), count=10)
            elif ev.event_type == "drum":
                pad_match = next((p for p in get_drum_pads(w, h) if p["key"] == ev.drum_key), None)
                if pad_match is not None:
                    self.trigger_drum(pad_match, now, vel=ev.vel, record=False)
                else:
                    self.audio.play_drum(ev.drum_key, velocity=ev.vel)

        seen: set[str] = set()
        active_progress: Dict[str, float] = {}

        for raw_label, raw_pts in hands_data:
            label = raw_label
            if label in seen:
                label = f"{label}2"
            seen.add(label)

            pts = self.smoother.smooth(label, raw_pts)
            hand_inst = self.instrument_for_hand(label)
            hand_col = INST_COLORS[hand_inst]
            hand_pan = -0.25 if label.startswith("Left") else 0.25

            # Skeleton + palm arc reticle
            for p in pts:
                cv2.circle(glow, p, 8, hand_col, -1)
                cv2.circle(work, p, 3, WHITE, -1, cv2.LINE_AA)
            size = dist(pts[0], pts[9]) + 1e-6
            draw_arc_reticle(glow, work, pts[9][0], pts[9][1], size, hand_col, now)

            pinch_d = dist(pts[4], pts[8])
            pinch_pt = ((pts[4][0] + pts[8][0]) // 2, (pts[4][1] + pts[8][1]) // 2)
            tip_idx = pts[8]

            hover_sign: Optional[str] = None
            if self.show_hud and self.drawing.get(label) is None:
                for key, x1, y1, x2, y2 in hud_card_rects(w, h):
                    if x1 <= tip_idx[0] <= x2 and y1 <= tip_idx[1] <= y2:
                        hover_sign = key
                        break

            candidate = hover_sign or (detect_sign(pts, size) if self.drawing.get(label) is None else None)
            index_extended = dist(pts[0], pts[8]) > dist(pts[0], pts[5]) * 1.15

            if self.drawing.get(label) is None:
                if hover_sign is None and index_extended and pinch_d < self.cfg.pinch_start_ratio * size:
                    self.drawing[label] = pinch_pt
                    self.last_pinch[label] = pinch_pt
                    candidate = None
            else:
                if pinch_d > self.cfg.pinch_release_ratio * size:
                    start = self.drawing[label]
                    self.drawing[label] = None
                    if start is not None:
                        self.add_string(start, self.last_pinch[label], inst=hand_inst)
                else:
                    self.last_pinch[label] = pinch_pt

            if self.drawing.get(label) is not None:
                self.sign_tracker.clear_hand(label)
                start_pt = self.drawing[label]
                assert start_pt is not None
                cv2.line(glow, start_pt, self.last_pinch[label], GOLD, 6)
                cv2.line(work, start_pt, self.last_pinch[label], WHITE, 1, cv2.LINE_AA)
                cv2.circle(glow, self.last_pinch[label], 14, GOLD, -1)
                for f in (8, 12):
                    self.prev_tip.pop((label, f), None)
                continue

            hold_dur = SIGNS[candidate]["hold"] if candidate in SIGNS else 0.7
            confirmed, progress, triggered, latched = self.sign_tracker.update(
                label, candidate, hold_dur, now
            )
            if confirmed is not None:
                cfg_s = SIGNS[confirmed]
                if not latched:
                    active_progress[confirmed] = max(active_progress.get(confirmed, 0.0), progress)
                    center = pts[9]
                    radius = max(24, int(size * 0.44))
                    cv2.ellipse(glow, center, (radius, radius), -90, 0, int(360 * progress), cfg_s["color"], 8)
                    cv2.ellipse(work, center, (radius, radius), -90, 0, int(360 * progress), WHITE, 2, cv2.LINE_AA)
                    cv2.putText(
                        work,
                        f"{cfg_s['label']} ({int(progress * 100)}%)",
                        (max(10, center[0] - 80), max(28, center[1] - radius - 12)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.50,
                        cfg_s["color"],
                        2,
                        cv2.LINE_AA,
                    )
                elif triggered:
                    self.apply_action(confirmed, now)
                else:
                    cv2.putText(
                        work,
                        f"{cfg_s['label']} - RELEASE",
                        (max(10, pts[9][0] - 85), max(28, pts[9][1] - 40)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.48,
                        WHITE,
                        2,
                        cv2.LINE_AA,
                    )
                for f in (8, 12):
                    self.prev_tip.pop((label, f), None)
                continue

            # Fingertip strums & air drum downward hits
            for f in (8, 12):
                cur = pts[f]
                prev = self.prev_tip.get((label, f))
                if prev is not None:
                    move_d = dist(prev, cur)
                    vel = min(1.0, max(0.35, move_d / 38.0))
                    for s in self.strings:
                        if now - s["last"] > self.cfg.string_cooldown_s and crosses(prev, cur, s["a"], s["b"]):
                            hit = intersection_point(prev, cur, s["a"], s["b"])
                            self.trigger_string(s, hit, hand_inst, vel, now, pan=hand_pan)
                    if pads and cur[1] - prev[1] > self.cfg.drum_min_downward_px:
                        for pad in pads:
                            if (
                                now - self.drum_last.get(pad["key"], -10.0) > self.cfg.drum_cooldown_s
                                and dist(cur, (pad["cx"], pad["cy"])) <= pad["r"]
                            ):
                                hit_vel = min(1.0, max(0.5, (cur[1] - prev[1]) / 32.0))
                                self.trigger_drum(pad, now, vel=hit_vel)
                self.prev_tip[(label, f)] = cur
                cv2.circle(glow, cur, 12, GOLD, -1)

        # Clean up hands that left frame
        for key in [k for k in self.prev_tip if k[0] not in seen]:
            self.prev_tip.pop(key, None)
        for label in [k for k in self.drawing if k not in seen]:
            self.drawing.pop(label, None)
        self.smoother.drop_missing(seen)
        self.sign_tracker.drop_missing(seen)

        # Draw pads, strings, particle FX & fast quarter-res bloom
        if self.drums_on:
            draw_drum_pads(glow, work, pads, self.drum_last, now)
        for s in self.strings:
            draw_string(glow, work, s, self.scale_notes, now)
        self.fx.update_and_draw(glow, work, dt)

        out = apply_bloom(
            work,
            glow,
            dark_mode=self.dark_mode,
            scale=self.cfg.bloom_scale,
            sigma=self.cfg.bloom_sigma,
        )

        if self.show_hud:
            draw_hud(
                out,
                num_strings=len(self.strings),
                fps=self.fps_smooth,
                scale_name=self.scale_name,
                inst_mode=self.inst_mode,
                muted=self.audio.muted,
                loop_label=self.loop.label_and_duration(now),
                loop_state=self.loop.state,
                loop_prog=loop_prog,
                active_progress=active_progress,
                status_msg=self.status_msg,
                show_status=now < self.status_until,
                now=now,
            )
        return out

    def run(self) -> int:
        """Open camera & MediaPipe Hands and run the real-time loop with safe cleanup."""
        os.environ.setdefault("GLOG_minloglevel", "2")
        os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
        import mediapipe as mp

        print("Synthesizing Guitar, Bass, Arc Synth & Air Drum banks...")
        audio_ok = self.audio.initialize()
        if audio_ok:
            print(f"Audio ready in {self.audio.init_time_ms:.0f} ms (buffer={self.cfg.audio_buffer})")
        else:
            print(f"[WARN] Audio unavailable ({self.audio.last_error}). Running in visual-only mode.")

        mp_hands = mp.solutions.hands
        connections = mp_hands.HAND_CONNECTIONS
        hands = None
        cap = None
        try:
            hands = mp_hands.Hands(
                max_num_hands=self.cfg.max_num_hands,
                model_complexity=self.cfg.model_complexity,
                min_detection_confidence=self.cfg.min_detection_confidence,
                min_tracking_confidence=self.cfg.min_tracking_confidence,
            )

            print("Opening camera... if your OS asks, click ALLOW.")
            backend = cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY
            for _ in range(self.cfg.camera_retry_attempts):
                cap = cv2.VideoCapture(self.cfg.camera_index, backend)
                if cap.isOpened() and cap.read()[0]:
                    break
                cap.release()
                cap = None
                time.sleep(self.cfg.camera_retry_delay_s)
            if cap is None:
                print("\nCamera not available. Allow camera access and try again.")
                return 1

            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.cfg.camera_width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.cfg.camera_height)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

            start_now = time.monotonic()
            self.toast("AUDIO SILENT MODE" if not audio_ok else "AIR GUITAR STUDIO READY", start_now, 2.2)
            last_t = start_now

            while True:
                ok, raw = cap.read()
                if not ok:
                    print("\nCamera stream ended.")
                    break
                now = time.monotonic()
                dt = max(1e-3, min(0.1, now - last_t))
                last_t = now

                frame = cv2.flip(raw, 1)
                h, w = frame.shape[:2]
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                rgb.flags.writeable = False
                res = hands.process(rgb)

                hands_data: List[Tuple[str, List[Tuple[int, int]]]] = []
                if res.multi_hand_landmarks:
                    for hi, lm in enumerate(res.multi_hand_landmarks):
                        label = res.multi_handedness[hi].classification[0].label
                        pts = [(int(p.x * w), int(p.y * h)) for p in lm.landmark]
                        hands_data.append((label, pts))
                        # Draw crisp hand skeleton connections on the source frame
                        col = INST_COLORS[self.instrument_for_hand(label)]
                        for a, b in connections:
                            cv2.line(frame, pts[a], pts[b], col, 2, cv2.LINE_AA)

                out = self.process_frame(frame, hands_data, now, dt)
                cv2.imshow(self.cfg.window_title, out)
                key = cv2.waitKey(1) & 0xFF
                if key != 255:
                    self.handle_key(key, now)

                if self.should_quit or cv2.getWindowProperty(self.cfg.window_title, cv2.WND_PROP_VISIBLE) < 1:
                    break
            return 0
        finally:
            if cap is not None:
                cap.release()
            if hands is not None:
                hands.close()
            self.audio.close()
            cv2.destroyAllWindows()
