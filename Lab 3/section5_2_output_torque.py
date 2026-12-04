"""Section 5.2 - Output torque vs scale (lever arm), rising and falling sweeps.

Bolt the lever arm to the carrier. Rest the 100 mm point on the scale with
the arm horizontal. Zero the scale with the arm resting on it.

Commands torque the same way as tview `d pos nan 0 … p0 d0 i0 f…`
(kp=kd=ki scales 0, feedforward_torque). Torque stays streaming while you type
the scale reading (avoids command timeout).

Live plot: commanded FF torque vs register (measured) torque vs time, plus
scale-derived points as you enter readings.

With the 100 mm arm, the scale reads ~1.02 kg at 1 N·m.

Requires gear ratio set. Close tview. Wear safety glasses.

  python section5_2_output_torque.py
  python section5_2_output_torque.py --analyze --no-show
"""

from __future__ import annotations

import argparse
import asyncio
import math
import subprocess
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import moteus
import numpy as np
import pandas as pd


MOTOR_ID = 1
# Cap near the test range — not the 9.8 peak — so a runaway is limited.
MAX_TORQUE_NM = 1.2
GEAR_RATIO = 6.0
LEVER_RADIUS_M = 0.100
G = 9.81

# Positive command must press the arm onto the scale. Flip if your arm is mirrored.
TORQUE_SIGN = +1.0

# Output torques [N·m] — rising then falling, one direction only within each sweep.
TORQUE_STEPS_NM = [round(x, 1) for x in np.arange(0.2, 1.01, 0.1)]
HOLD_S = 3.0
SAMPLE_DT_S = 0.02
COMMAND_TIMEOUT_S = 2.0  # kit default 0.1s drops torque while typing/plotting
PLOT_WINDOW_S = 60.0
PLOT_REFRESH_S = 0.25

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "lab3_data"
PLOTS_DIR = HERE / "Plots"
DATA_DIR.mkdir(exist_ok=True)
PLOTS_DIR.mkdir(exist_ok=True)

CSV_PATH = DATA_DIR / "section5_2_output_torque.csv"
FIT_CSV = DATA_DIR / "section5_2_efficiency.csv"
PLOT_PNG = PLOTS_DIR / "section5_2_output_torque.png"
LIVE_PNG = PLOTS_DIR / "section5_2_live_torque.png"


def ensure_gear_ratio():
    cfg_path = DATA_DIR / "section5_2_ratio.cfg"
    cfg_path.write_text(
        "\n".join([
            f"conf set motor_position.rotor_to_output_ratio {1.0 / GEAR_RATIO:.8f}",
            # Must be >> SAMPLE_DT_S + UI stalls, or torque dies mid-hold (register τ→0).
            f"conf set servo.default_timeout_s {COMMAND_TIMEOUT_S}",
            "conf set servo.default_accel_limit nan",
            "conf set servo.default_velocity_limit nan",
            "conf set servopos.position_min nan",
            "conf set servopos.position_max nan",
            "",
        ]),
        encoding="utf-8",
    )
    print(f"Ensuring gear ratio via {cfg_path.name}...")
    try:
        result = subprocess.run(
            [
                sys.executable, "-m", "moteus.moteus_tool",
                "--target", str(MOTOR_ID),
                "--write-config", str(cfg_path),
            ],
            check=False,
            capture_output=True,
            text=True,
            timeout=15,
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError("moteus_tool hung. Close tview and retry.") from exc
    if result.returncode != 0:
        raise RuntimeError("moteus_tool --write-config failed.")
    print(f"Ratio OK (output units); command timeout={COMMAND_TIMEOUT_S}s.")


def parse_scale_reading(text: str) -> float:
    """Accept grams ('123.4', '123.4g') or kilograms ('0.123', '0.123kg')."""
    s = text.strip().lower().replace(" ", "")
    if s.endswith("kg"):
        return float(s[:-2]) * 1000.0
    if s.endswith("g"):
        return float(s[:-1])
    value = float(s)
    if value < 5.0:
        return value * 1000.0
    return value


def torque_from_scale_g(scale_g: float) -> float:
    return (scale_g / 1000.0) * G * LEVER_RADIUS_M


class LiveTorquePlot:
    """Realtime commanded FF torque vs register torque; scale points as entered."""

    def __init__(self, enabled: bool = True):
        self.enabled = enabled
        self.t0 = time.perf_counter()
        self.last_draw = 0.0
        self.times: list[float] = []
        self.cmd: list[float] = []
        self.meas: list[float] = []
        self.scale_t: list[float] = []
        self.scale_cmd: list[float] = []
        self.scale_meas: list[float] = []
        self.fig = None
        self.ax_time = None
        self.ax_xy = None
        self.line_cmd = None
        self.line_meas = None
        self.scatter_scale = None
        if enabled:
            plt.ion()
            self.fig, (self.ax_time, self.ax_xy) = plt.subplots(
                1, 2, figsize=(11, 4.2)
            )
            self.line_cmd, = self.ax_time.plot([], [], label="Commanded FF τ")
            self.line_meas, = self.ax_time.plot([], [], label="Register τ (measured)")
            self.ax_time.set_xlabel("Time [s]")
            self.ax_time.set_ylabel("Torque [N·m]")
            self.ax_time.set_title("Live torque")
            self.ax_time.grid(True)
            self.ax_time.legend(loc="upper right", fontsize=8)

            self.scatter_scale = self.ax_xy.scatter(
                [], [], c="C2", label="Scale τ", zorder=3
            )
            self.ax_xy.plot([0, 1.1], [0, 1.1], "k--", alpha=0.35, label="ideal")
            self.ax_xy.set_xlabel("Commanded |τ| [N·m]")
            self.ax_xy.set_ylabel("Scale-measured τ [N·m]")
            self.ax_xy.set_title("Scale checkpoints")
            self.ax_xy.set_xlim(0, max(TORQUE_STEPS_NM) + 0.15)
            self.ax_xy.set_ylim(0, max(TORQUE_STEPS_NM) + 0.15)
            self.ax_xy.grid(True)
            self.ax_xy.legend(loc="upper left", fontsize=8)
            self.fig.tight_layout()
            self.fig.show()
            self.fig.canvas.flush_events()

    def _elapsed(self) -> float:
        return time.perf_counter() - self.t0

    def add_sample(self, cmd_nm: float, meas_nm: float, force: bool = False):
        if not self.enabled:
            return
        t = self._elapsed()
        self.times.append(t)
        self.cmd.append(cmd_nm)
        self.meas.append(meas_nm)
        if force or (t - self.last_draw) >= PLOT_REFRESH_S:
            self._redraw()
            self.last_draw = t

    def add_scale_point(self, cmd_abs_nm: float, scale_tau_nm: float):
        if not self.enabled:
            return
        self.scale_t.append(self._elapsed())
        self.scale_cmd.append(abs(cmd_abs_nm))
        self.scale_meas.append(abs(scale_tau_nm))
        self._redraw()

    def _redraw(self):
        if not self.enabled or self.fig is None:
            return
        t = np.asarray(self.times, dtype=float)
        if t.size == 0:
            return
        t_min = max(0.0, t[-1] - PLOT_WINDOW_S)
        mask = t >= t_min
        self.line_cmd.set_data(t[mask], np.asarray(self.cmd)[mask])
        self.line_meas.set_data(t[mask], np.asarray(self.meas)[mask])
        self.ax_time.relim()
        self.ax_time.autoscale_view()
        if self.scale_cmd:
            offsets = np.column_stack([self.scale_cmd, self.scale_meas])
            self.scatter_scale.set_offsets(offsets)
        # Avoid plt.pause here — it stalls the asyncio control loop and can
        # trip servo.default_timeout_s so register torque collapses to ~0.
        self.fig.canvas.draw_idle()
        self.fig.canvas.flush_events()

    def finalize(self):
        if not self.enabled or self.fig is None:
            return
        self._redraw()
        self.fig.savefig(LIVE_PNG, dpi=150)
        print("Saved live plot:", LIVE_PNG)
        plt.ioff()


async def stream_torque(
    controller,
    torque_nm: float,
    start_pos: float,
    stop_event: asyncio.Event,
    plot: LiveTorquePlot | None = None,
):
    """Keep commanding torque until stop_event is set."""
    last = None
    while not stop_event.is_set():
        last = await controller.set_position(
            position=math.nan,
            velocity=0.0,
            kp_scale=0.0,
            kd_scale=0.0,
            ilimit_scale=0.0,
            feedforward_torque=torque_nm,
            maximum_torque=MAX_TORQUE_NM,
            query=True,
        )
        mode = last.values.get(moteus.Register.MODE, None)
        fault = last.values.get(moteus.Register.FAULT, 0) or 0
        # mode 11 = timeout — command stream stalled; clear with set_stop.
        if mode == 11:
            await controller.set_stop()
            raise RuntimeError(
                f"Command timeout (mode=11) while holding {torque_nm} N·m. "
                "Close extra plots / raise COMMAND_TIMEOUT_S and retry."
            )
        if mode == 1 or (fault and fault < 96):
            raise RuntimeError(
                f"Fault {fault} (mode={mode}) while holding {torque_nm} N·m."
            )
        tau_reg = float(last.values[moteus.Register.TORQUE])
        if plot is not None:
            plot.add_sample(torque_nm, tau_reg)
        await asyncio.sleep(SAMPLE_DT_S)
    return last


async def hold_torque_and_read_scale(
    controller,
    torque_nm: float,
    start_pos: float,
    prompt: str,
    plot: LiveTorquePlot | None = None,
):
    """Stream torque through settle + scale prompt; return (last_result, scale_g)."""
    stop_event = asyncio.Event()
    task = asyncio.create_task(
        stream_torque(controller, torque_nm, start_pos, stop_event, plot=plot)
    )
    try:
        print(
            f"  Settling {HOLD_S:.0f} s — wait until the scale number stops changing, "
            "then enter it."
        )
        t0 = time.perf_counter()
        last_print = 0.0
        while time.perf_counter() - t0 < HOLD_S:
            if task.done():
                await task
            now = time.perf_counter() - t0
            if now - last_print >= 1.0 and plot is not None and plot.meas:
                print(
                    f"    t={now:.1f}s  cmd={torque_nm:+.2f}  "
                    f"register τ={plot.meas[-1]:+.3f} N·m"
                )
                last_print = now
            await asyncio.sleep(0.25)
        while True:
            raw = (await asyncio.to_thread(
                input,
                prompt + "(wait for a steady reading) ",
            )).strip()
            try:
                scale_g = parse_scale_reading(raw)
                break
            except ValueError:
                print("  Could not parse — try e.g. 510 or 0.510kg")
        stop_event.set()
        last = await task
        return last, scale_g
    except Exception:
        stop_event.set()
        task.cancel()
        try:
            await task
        except (asyncio.CancelledError, Exception):
            pass
        raise


async def run_sweep(
    controller,
    torques,
    sweep_name: str,
    start_pos: float,
    plot: LiveTorquePlot | None = None,
):
    rows = []
    print(f"\n=== {sweep_name} sweep ===")
    print("Enter scale reading when prompted (grams, or append kg).")
    print("Torque stays commanded while you type (timeout-safe).")
    print("Live plot: commanded FF τ vs register τ; scale points when entered.")
    for tau_cmd in torques:
        signed = TORQUE_SIGN * tau_cmd
        # Clear timeout/fault latch before each step so FF torque can re-engage.
        await controller.set_stop()
        here = await controller.query()
        step_start = float(here.values[moteus.Register.POSITION])
        print(f"\nCommanding {signed:+.1f} N·m at output "
              f"(motor ≈ {signed / GEAR_RATIO:.3f} N·m)...")
        result, scale_g = await hold_torque_and_read_scale(
            controller,
            signed,
            step_start,
            f"  Scale reading for {tau_cmd:.1f} N·m [g or kg]: ",
            plot=plot,
        )
        tau_reg = float(result.values[moteus.Register.TORQUE])
        pos = float(result.values[moteus.Register.POSITION])
        tau_meas = torque_from_scale_g(scale_g)
        print(f"  scale={scale_g:.1f} g → τ_meas={tau_meas:.4f} N·m "
              f"(register τ={tau_reg:.4f} N·m)")
        if plot is not None:
            plot.add_scale_point(tau_cmd, tau_meas)
        rows.append({
            "sweep": sweep_name,
            "command_torque_nm": tau_cmd,
            "signed_command_torque_nm": signed,
            "register_torque_nm": tau_reg,
            "scale_g": scale_g,
            "measured_torque_nm": tau_meas,
            "position_rev": pos,
            "lever_radius_m": LEVER_RADIUS_M,
            "torque_sign": TORQUE_SIGN,
        })
        # Checkpoint so a later abort keeps earlier readings.
        pd.DataFrame(rows).to_csv(
            DATA_DIR / f"section5_2_{sweep_name}_partial.csv", index=False
        )
    return rows


async def run_capture(no_show: bool = False):
    ensure_gear_ratio()
    print("Setup check:")
    print(f"  Lever radius = {LEVER_RADIUS_M * 1000:.0f} mm")
    print(f"  At 1 N·m, scale ≈ {1.0 / (G * LEVER_RADIUS_M):.2f} kg")
    print(f"  TORQUE_SIGN = {TORQUE_SIGN:+.0f}  "
          "(flip at top of script if positive lifts the arm off the scale)")
    print(f"  MAX_TORQUE_NM = {MAX_TORQUE_NM} (test cap, not 9.8 peak)")
    print("  Zero the scale with the arm resting on it, arm horizontal.")
    print("  Arm tip must stay planted on the scale — if it slowly digs in,")
    print("  the reading will climb even at constant commanded torque.")
    await asyncio.to_thread(input, "Press Enter when ready to start the rising sweep...")

    plot = LiveTorquePlot(enabled=not no_show)
    controller = moteus.Controller(id=MOTOR_ID)
    await controller.set_stop()
    first = await controller.query()
    start_pos = float(first.values[moteus.Register.POSITION])
    rows = []
    try:
        rows.extend(
            await run_sweep(controller, TORQUE_STEPS_NM, "rising", start_pos, plot=plot)
        )
        print("\nNow the falling sweep — do not reverse mid-sweep.")
        last_tau = TORQUE_SIGN * TORQUE_STEPS_NM[-1]
        stop_event = asyncio.Event()
        hold_task = asyncio.create_task(
            stream_torque(controller, last_tau, start_pos, stop_event, plot=plot)
        )
        try:
            await asyncio.to_thread(input, "Press Enter to start falling...")
        finally:
            stop_event.set()
            try:
                await hold_task
            except Exception:
                pass
        rows.extend(
            await run_sweep(
                controller,
                list(reversed(TORQUE_STEPS_NM)),
                "falling",
                start_pos,
                plot=plot,
            )
        )
    finally:
        await controller.set_stop()
        print("Motor stopped.")
        plot.finalize()

    df = pd.DataFrame(rows)
    df.to_csv(CSV_PATH, index=False)
    print("Saved:", CSV_PATH)
    return df


def analyze(df: pd.DataFrame | None = None, show: bool = True):
    if df is None:
        if not CSV_PATH.exists():
            raise FileNotFoundError(f"Missing {CSV_PATH}. Run without --analyze first.")
        df = pd.read_csv(CSV_PATH)

    results = []
    fig, ax = plt.subplots(figsize=(7.5, 5))
    for sweep, color in [("rising", "C0"), ("falling", "C1")]:
        sub = df[df["sweep"] == sweep]
        if sub.empty:
            continue
        x = sub["command_torque_nm"].to_numpy(dtype=float)
        y = sub["measured_torque_nm"].to_numpy(dtype=float)
        slope, intercept = np.polyfit(x, y, 1)
        x_line = np.linspace(x.min(), x.max(), 50)
        ax.scatter(x, y, label=f"{sweep} data", color=color)
        ax.plot(
            x_line, slope * x_line + intercept, color=color,
            label=f"{sweep} fit: slope={slope:.3f}",
        )
        results.append({
            "sweep": sweep,
            "slope": float(slope),
            "intercept_nm": float(intercept),
        })
        print(f"{sweep}: slope={slope:.4f}, intercept={intercept:.4f} N·m")

    ax.plot([0, 1], [0, 1], "k--", alpha=0.4, label="ideal slope=1")
    ax.set_xlabel("Commanded output torque [N·m]")
    ax.set_ylabel("Measured output torque [N·m]")
    ax.set_title("Q5.2 Output torque: rising vs falling")
    ax.grid(True)
    ax.legend()
    fig.tight_layout()
    fig.savefig(PLOT_PNG, dpi=150)
    print("Saved plot:", PLOT_PNG)
    if show:
        plt.show()
    else:
        plt.close(fig)

    by_sweep = {r["sweep"]: r for r in results}
    if "rising" in by_sweep and "falling" in by_sweep:
        eta_forward = by_sweep["rising"]["slope"]
        eta_backdrive = (
            1.0 / by_sweep["falling"]["slope"]
            if by_sweep["falling"]["slope"] else float("nan")
        )
        print("\nEfficiency from fitted slopes:")
        print(f"  Rising (motor → output):  η = slope_rise = {eta_forward:.4f}")
        print(f"  Falling (output → motor): η = 1/slope_fall = {eta_backdrive:.4f}")
        print("  Rising sweep: motor drives the output (gears wind up into the scale).")
        print("  Falling sweep: output drives the motor (scale + compliance push back).")
        results.append({
            "sweep": "efficiency",
            "eta_motor_drives_output": eta_forward,
            "eta_output_drives_motor": eta_backdrive,
            "slope_rising": by_sweep["rising"]["slope"],
            "slope_falling": by_sweep["falling"]["slope"],
            "slope_ratio_rise_over_fall": (
                by_sweep["rising"]["slope"] / by_sweep["falling"]["slope"]
                if by_sweep["falling"]["slope"] else float("nan")
            ),
        })
        print(
            "\nKt note: moteus commanded torque assumes a Kt. "
            "Relative slope ratio is less sensitive to Kt than absolute η."
        )

    pd.DataFrame(results).to_csv(FIT_CSV, index=False)
    print("Saved:", FIT_CSV)
    return df, results


async def main_async(args):
    if args.analyze:
        analyze(show=not args.no_show)
        return
    df = await run_capture(no_show=args.no_show)
    analyze(df, show=not args.no_show)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analyze", action="store_true")
    parser.add_argument("--no-show", action="store_true")
    args = parser.parse_args()
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
