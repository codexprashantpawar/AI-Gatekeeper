"""Configure the API camera without editing a tracked profile or starting the UI."""

import argparse

from app.config import load_profile, settings
from app.roi import load_zone, save_zone, zone_path


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    modes = ap.add_mutually_exclusive_group()
    modes.add_argument("--auto", action="store_true", help="Scan the lane and infer its plate angle")
    modes.add_argument(
        "--roll",
        type=float,
        help="Degrees down to the right, negative down to the left",
    )
    modes.add_argument("--disable", action="store_true", help="Disable the extra lane")
    ap.add_argument(
        "--roi",
        type=float,
        nargs=4,
        metavar=("LEFT", "TOP", "RIGHT", "BOTTOM"),
        help="Normalized source rectangle. Defaults to the full frame with --roll.",
    )
    args = ap.parse_args()
    zone = load_zone(load_profile(), live=True)
    if args.roi and args.roll is None and not args.auto:
        ap.error("--roi requires --roll or --auto")
    if args.disable or args.auto or args.roll is not None:
        value = (
            {**zone, "enabled": False}
            if args.disable
            else {
                "enabled": True,
                "roi": args.roi or [0, 0, 1, 1],
                **({"auto": True} if args.auto else {"roll_deg": args.roll}),
            }
        )
        try:
            zone = save_zone(value)
        except ValueError as exc:
            ap.error(str(exc))
        print("Saved. Restart the running camera service to apply.")
    print("Camera", settings.camera_id)
    print("Settings", zone_path().resolve())
    print("Lane", zone)


if __name__ == "__main__":
    main()
