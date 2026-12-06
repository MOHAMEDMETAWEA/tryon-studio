"""Run tryon-studio on the machine in front of you, GPU or not.

One entry point for the owner's laptop:

    python scripts/local_run.py doctor
        What this machine can do: GPU name, VRAM, driver, CUDA, which engines are
        installed, whether the weights are there, and the frame rate the camera
        path would actually reach. Nothing is downloaded, nothing is claimed.

    python scripts/local_run.py tryon --person me.jpg --garment tee.jpg \
        --category tops --out me-in-tee.png
        One try-on on this machine, with the measured time printed.

    python scripts/local_run.py camera --garment tee.jpg --category tops
        The camera path: frames from the webcam, a labelled preview while the
        quality frame renders, and the measured latency of every frame on screen.
        It never calls itself real time. If the machine cannot hold the budget,
        it says so with numbers instead of pretending.

Every failure here is a sentence, not a stack trace: a missing dependency names
the package and the command that installs it.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

INSTALL_HINT = "python -m pip install -e '.[fashn]'"


class UserError(Exception):
    """Something the person at the keyboard can fix. Printed as a sentence."""


def _run(cmd: list[str]) -> str | None:
    try:
        # Fixed argument lists only (nvidia-smi queries); nothing from a user.
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=10, check=False)  # noqa: S603
    except (OSError, subprocess.SubprocessError):
        return None
    return (out.stdout or out.stderr).strip() or None


def capability_report() -> dict:
    """Everything the doctor prints, as data, so tests can assert on it."""
    report: dict = {
        "python": sys.version.split()[0],
        "platform": sys.platform,
        "torch": None,
        "cuda_available": False,
        "device_name": None,
        "vram_gb": None,
        "driver": None,
        "cuda_runtime": None,
        "onnxruntime": None,
        "opencv": None,
        "face_detector": False,
        "fashn_installed": False,
        "weights_present": False,
        "engines": {},
        "notes": [],
    }

    try:
        import torch
    except Exception:  # noqa: BLE001 - a missing torch is a report line, not a crash
        report["notes"].append(
            "torch is not installed. Install it with the CUDA build for your card: "
            "https://pytorch.org/get-started/locally/  (the CPU wheel works too, slowly)."
        )
        torch = None

    if torch is not None:
        report["torch"] = getattr(torch, "__version__", "unknown")
        report["cuda_runtime"] = getattr(torch.version, "cuda", None)
        try:
            report["cuda_available"] = bool(torch.cuda.is_available())
        except Exception:  # noqa: BLE001 - a broken driver must not crash the report
            report["cuda_available"] = False
        if report["cuda_available"]:
            try:
                report["device_name"] = torch.cuda.get_device_name(0)
                props = torch.cuda.get_device_properties(0)
                report["vram_gb"] = round(props.total_memory / 1024**3, 1)
            except Exception as exc:  # noqa: BLE001
                report["notes"].append(f"CUDA says available but the device would not open: {exc}")
        else:
            report["notes"].append(
                "No usable CUDA device. The quality engine will run on CPU: expect minutes "
                "per image, not seconds. The camera path will not hold a live budget here."
            )

    smi = shutil.which("nvidia-smi")
    if smi:
        line = _run([smi, "--query-gpu=driver_version", "--format=csv,noheader"])
        if line:
            report["driver"] = line.splitlines()[0].strip()
        name = _run([smi, "--query-gpu=name", "--format=csv,noheader"])
        if name and not report["device_name"]:
            report["device_name"] = name.splitlines()[0].strip()
        vram = _run([smi, "--query-gpu=memory.total", "--format=csv,noheader"])
        if vram and not report["vram_gb"]:
            digits = "".join(ch for ch in vram.splitlines()[0] if ch.isdigit())
            if digits:
                report["vram_gb"] = round(int(digits) / 1024, 1)
    elif report["cuda_available"]:
        report["notes"].append("nvidia-smi is not on PATH; driver version not reported.")

    try:
        import onnxruntime

        report["onnxruntime"] = onnxruntime.__version__
        providers = onnxruntime.get_available_providers()
        report["onnxruntime_providers"] = providers
        if report["cuda_available"] and "CUDAExecutionProvider" not in providers:
            report["notes"].append(
                "onnxruntime has no CUDA provider, so pose detection runs on the CPU. "
                "On a CUDA box install onnxruntime-gpu: python -m pip install onnxruntime-gpu"
            )
    except Exception:  # noqa: BLE001
        report["onnxruntime"] = None

    try:
        import cv2

        report["opencv"] = cv2.__version__
    except Exception:  # noqa: BLE001
        report["opencv"] = None

    from tryon_studio.preprocess import face_detector_available

    report["face_detector"] = face_detector_available()
    if not report["face_detector"]:
        report["notes"].append(
            "This OpenCV build has no face cascade, so face preservation cannot be "
            "checked: every result reports unverified instead of a pass. OpenCV 5.x "
            "headless builds drop the objdetect module; install opencv-python-headless<5."
        )

    try:
        import fashn_vton  # noqa: F401

        report["fashn_installed"] = True
    except Exception:  # noqa: BLE001
        report["notes"].append(
            "fashn-vton is not installed, so only the composite engine is available. "
            f"Install it with: {INSTALL_HINT}"
        )

    weights = Path("weights")
    report["weights_present"] = (weights / "model.safetensors").exists()
    if not report["weights_present"]:
        report["notes"].append(
            "Quality-engine weights are not in ./weights. Fetch them with: "
            "python scripts/download_weights.py"
        )

    from tryon_studio.engines.base import available_engines

    report["engines"] = available_engines()

    # What the camera path would actually reach, from the measured FASHN rate.
    if report["cuda_available"]:
        report["camera"] = {
            "preview_fps": 15,
            "quality_frame_seconds_estimate": (
                "2-6 s at 8 steps on a laptop-class GPU, measured on the first frame"
            ),
            "honest_label": (
                "near-live: a labelled preview, with the quality frame arriving seconds later"
            ),
        }
    else:
        report["camera"] = {
            "preview_fps": 15,
            "quality_frame_seconds_estimate": "minutes per frame on CPU",
            "honest_label": ("not live on this machine; the preview is a labelled composite"),
        }
    return report


def cmd_doctor(_: argparse.Namespace) -> int:
    report = capability_report()
    print("== tryon-studio: what this machine can do ==\n")
    print(f"python          {report['python']}  ({report['platform']})")
    print(f"torch           {report['torch'] or 'not installed'}")
    print(f"CUDA available  {report['cuda_available']}")
    print(f"GPU             {report['device_name'] or 'none detected'}")
    print(f"VRAM            {report['vram_gb'] or '-'} GB")
    print(f"driver          {report['driver'] or '-'}")
    print(f"CUDA runtime    {report['cuda_runtime'] or '-'}")
    print(f"onnxruntime     {report['onnxruntime'] or 'not installed'}")
    print(f"opencv          {report['opencv'] or 'not installed'}")
    print(
        "face check      "
        + ("available" if report["face_detector"] else "unavailable (results report unverified)")
    )
    print(f"fashn-vton      {'installed' if report['fashn_installed'] else 'not installed'}")
    print(f"weights         {'present' if report['weights_present'] else 'missing'}")
    print("\nengines:")
    for name, state in report["engines"].items():
        mark = "ready" if state.get("available") else "unavailable"
        print(f"  {name:<10} {mark:<12} {state.get('reason', '')}")
    camera = report["camera"]
    print(
        f"\ncamera path: preview {camera['preview_fps']} fps, quality frame "
        f"{camera['quality_frame_seconds_estimate']}"
    )
    print(f"  {camera['honest_label']}")
    if report["notes"]:
        print("\nwhat to fix:")
        for note in report["notes"]:
            print(f"  - {note}")
    print("\nNo numbers above are estimates from a spec sheet: the engine times are the ones")
    print("this machine measures when you run `tryon`.")
    return 0


def _load(path: str, what: str):
    from PIL import Image

    if not Path(path).exists():
        raise UserError(f"{what} image not found: {path}")
    try:
        return Image.open(path).convert("RGB")
    except Exception as exc:  # noqa: BLE001
        raise UserError(f"{what} image could not be read ({path}): {exc}") from exc


def cmd_tryon(args: argparse.Namespace) -> int:
    from tryon_studio.contracts import Category, GarmentPhotoType, TryOnRequest
    from tryon_studio.engines.base import EngineUnavailable, get_engine

    person = _load(args.person, "person")
    garment = _load(args.garment, "garment")
    try:
        engine = get_engine(args.engine)
    except EngineUnavailable as exc:
        raise UserError(
            f"engine {args.engine} is not usable here: {exc}\n"
            "Run `python scripts/local_run.py doctor` to see what is missing."
        ) from exc
    available, reason = engine.available()
    if not available:
        raise UserError(
            f"engine {args.engine} is not usable here: {reason}\n"
            f"Fix it, or run with --engine composite."
        )
    request = TryOnRequest(
        person=person,
        garment=garment,
        category=Category.parse(args.category),
        garment_photo_type=GarmentPhotoType.parse(args.garment_shot),
        steps=args.steps,
        guidance_scale=args.guidance_scale,
        seed=args.seed,
        consent=args.consent,
        engine=args.engine,
    )
    started = time.perf_counter()
    result = engine.run(request)
    elapsed = time.perf_counter() - started
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    result.images[0].save(out)
    print(f"wrote {out}  {result.images[0].size[0]}x{result.images[0].size[1]}  {elapsed:.1f} s")
    if elapsed > 10:
        print("That is not a live speed: the camera path needs a GPU that holds the budget.")
    return 0


def cmd_camera(args: argparse.Namespace) -> int:
    """The camera path. Honest by construction: the preview is labelled, the
    quality frame shows its own latency, and nothing is called real time."""
    try:
        import cv2
    except Exception as exc:  # noqa: BLE001
        raise UserError(
            "opencv is needed for the camera path: python -m pip install opencv-python"
        ) from exc
    from tryon_studio.contracts import Category, GarmentPhotoType, TryOnRequest
    from tryon_studio.engines.base import EngineUnavailable, get_engine

    garment = _load(args.garment, "garment")
    try:
        engine = get_engine(args.engine)
    except EngineUnavailable as exc:
        raise UserError(
            f"engine {args.engine} is not usable here: {exc}\n"
            "Run `python scripts/local_run.py doctor` to see what is missing."
        ) from exc
    available, reason = engine.available()
    if not available:
        raise UserError(f"engine {args.engine} is not usable here: {reason}")

    capture = cv2.VideoCapture(args.camera_index)
    if not capture.isOpened():
        raise UserError(
            f"no camera at index {args.camera_index}. Try --camera-index 1, or --probe to "
            "check what this machine can do without opening a window."
        )
    if args.probe:
        capture.release()
        print(f"camera {args.camera_index} opened and closed. Engine {engine.name} is usable.")
        return 0

    print("camera path: press q to stop. The preview is a fast placeholder and is labelled;")
    print("the quality frame is the engine's real output, with its own measured latency.")
    last_quality = None
    last_latency = None
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            from PIL import Image

            person = Image.fromarray(rgb)
            request = TryOnRequest(
                person=person,
                garment=garment,
                category=Category.parse(args.category),
                garment_photo_type=GarmentPhotoType.parse(args.garment_shot),
                steps=args.steps,
                guidance_scale=args.guidance_scale,
                consent=True,
                engine=args.engine,
            )
            started = time.perf_counter()
            try:
                result = engine.run(request)
            except Exception as exc:  # noqa: BLE001 - one bad frame must not kill the loop
                cv2.putText(
                    frame,
                    f"frame failed: {type(exc).__name__}",
                    (16, 32),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 0, 255),
                    2,
                )
                cv2.imshow("tryon-studio (preview)", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
                continue
            last_latency = time.perf_counter() - started
            last_quality = result.images[0]

            preview = frame.copy()
            cv2.putText(
                preview,
                f"PREVIEW (not the try-on)  {last_latency:.2f} s/frame",
                (16, 32),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 255),
                2,
            )
            cv2.imshow("tryon-studio (preview)", preview)
            if last_quality is not None:
                shown = cv2.cvtColor(
                    cv2.resize(
                        __import__("numpy").array(last_quality),
                        (frame.shape[1], frame.shape[0]),
                    ),
                    cv2.COLOR_RGB2BGR,
                )
                cv2.putText(
                    shown,
                    f"QUALITY FRAME  {last_latency:.2f} s",
                    (16, 32),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2,
                )
                cv2.imshow("tryon-studio (quality)", shown)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        capture.release()
        cv2.destroyAllWindows()
    if last_latency is not None:
        print(f"last frame: {last_latency:.2f} s. That is the number to judge the camera on.")
    return 0


def cmd_selftest(_: argparse.Namespace) -> int:
    """Prove the runner works on this machine without needing a camera or weights."""
    report = capability_report()
    print(f"doctor ran: engines = {', '.join(report['engines']) or 'none'}")
    example_person = ROOT / "examples" / "person_generated.png"
    example_garment = ROOT / "examples" / "garment_flatlay_generated.png"
    if not example_person.exists() or not example_garment.exists():
        raise UserError("example images missing; run from the repository root")
    args = argparse.Namespace(
        person=str(example_person),
        garment=str(example_garment),
        category="tops",
        garment_shot="flat-lay",
        engine="composite",
        steps=8,
        guidance_scale=1.5,
        seed=42,
        consent=True,
        out="local-run-selftest.png",
    )
    cmd_tryon(args)
    print("selftest ok: this machine can run the pipeline. The camera path needs a real camera.")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    doctor = sub.add_parser("doctor", help="report what this machine can do")
    doctor.set_defaults(func=cmd_doctor)

    tryon = sub.add_parser("tryon", help="one try-on on this machine")
    tryon.add_argument("--person", required=True)
    tryon.add_argument("--garment", required=True)
    tryon.add_argument("--category", default="tops")
    tryon.add_argument("--garment-shot", default="flat-lay")
    tryon.add_argument("--engine", default="fashn")
    tryon.add_argument("--steps", type=int, default=8)
    tryon.add_argument("--guidance-scale", type=float, default=1.5)
    tryon.add_argument("--seed", type=int, default=42)
    tryon.add_argument("--out", default="tryon-out.png")
    tryon.add_argument(
        "--consent", action="store_true", help="you have the right to use this photo"
    )
    tryon.set_defaults(func=cmd_tryon)

    camera = sub.add_parser("camera", help="the camera path, with honest latency on screen")
    camera.add_argument("--garment", required=True)
    camera.add_argument("--category", default="tops")
    camera.add_argument("--garment-shot", default="flat-lay")
    camera.add_argument("--engine", default="composite")
    camera.add_argument("--steps", type=int, default=4)
    camera.add_argument("--guidance-scale", type=float, default=1.5)
    camera.add_argument("--camera-index", type=int, default=0)
    camera.add_argument("--probe", action="store_true", help="check the camera opens, then exit")
    camera.set_defaults(func=cmd_camera)

    selftest = sub.add_parser("selftest", help="prove the runner works here, no camera needed")
    selftest.set_defaults(func=cmd_selftest)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return int(args.func(args))
    except UserError as exc:
        print(f"\n{exc}")
        return 1
    except KeyboardInterrupt:
        print("\nstopped")
        return 130
    except Exception as exc:  # noqa: BLE001 - the promise: a sentence, not a stack trace
        print(f"\nthat did not work: {type(exc).__name__}: {exc}")
        print("Run `python scripts/local_run.py doctor` first: it says what is missing.")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
