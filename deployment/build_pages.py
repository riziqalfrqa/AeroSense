"""Build the GitHub Pages site from the same template used by Flask."""
import argparse
import shutil
from pathlib import Path
from urllib.parse import urlsplit

from jinja2 import Environment, FileSystemLoader, select_autoescape


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("api_origin")
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    origin = urlsplit(args.api_origin)
    if (
        origin.scheme != "https" or not origin.hostname or origin.username
        or origin.password or origin.path not in ("", "/")
        or origin.query or origin.fragment
    ):
        parser.error("Enter an HTTPS API origin without a path.")

    root = Path(__file__).resolve().parents[1]
    templates = Environment(
        loader=FileSystemLoader(root / "templates"),
        autoescape=select_autoescape(["html"]),
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    shutil.copytree(root / "static", args.output_dir / "static", dirs_exist_ok=True)
    page = templates.get_template("index.html").render(api_origin=args.api_origin.rstrip("/"))
    (args.output_dir / "index.html").write_text(page, encoding="utf-8")


if __name__ == "__main__":
    main()
