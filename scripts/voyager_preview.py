"""Copy the small Voyager manifest, optionally pinning a GHCR image or pull Secret."""

import argparse
import re
from pathlib import Path

import yaml

SOURCE = Path(__file__).resolve().parents[1] / "k8s/preview/POSCAR-JARVIS-Voyager.yaml"
PACKAGE = "ghcr.io/dragonwarrior100/poscar-jarvis"
LIMIT = 128_000


def render(digest: str | None = None, pull_secret: str | None = None) -> str:
    text = SOURCE.read_text(encoding="utf-8")
    if digest is not None:
        if not re.fullmatch(r"sha256:[0-9a-f]{64}", digest):
            raise ValueError(
                "Supply the published sha256 digest from the preview build."
            )
        text = text.replace(f"{PACKAGE}:workflow-preview", f"{PACKAGE}@{digest}")
    if pull_secret is not None:
        if len(pull_secret) > 253 or not all(
            re.fullmatch(r"[a-z0-9](?:[a-z0-9-]*[a-z0-9])?", part)
            for part in pull_secret.split(".")
        ):
            raise ValueError("Expected an existing Kubernetes image pull Secret name.")
        text = text.replace(
            "# imagePullSecrets: [{name: ghcr-pull}]",
            f'imagePullSecrets: [{{name: "{pull_secret}"}}]',
        )
    if len(text.encode()) >= LIMIT:
        raise ValueError("Voyager's 128 KB manifest limit would be exceeded.")
    deployment, service = yaml.safe_load_all(text)
    pod = deployment["spec"]["template"]["spec"]
    image = f"{PACKAGE}@{digest}" if digest else f"{PACKAGE}:workflow-preview"
    if (
        deployment["kind"] != "Deployment"
        or service["kind"] != "Service"
        or pod["containers"][0]["image"] != image
        or (pull_secret and pod.get("imagePullSecrets") != [{"name": pull_secret}])
    ):
        raise ValueError(
            "Unexpected preview template. Check the image and pull settings."
        )
    return text


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--digest", help="Pin a published sha256 digest instead of the rolling tag."
    )
    parser.add_argument(
        "--pull-secret", help="Name of an existing GHCR registry Secret."
    )
    args = parser.parse_args()
    if args.output.resolve() == SOURCE.resolve():
        parser.error("Choose a destination outside the template.")
    try:
        text = render(args.digest, args.pull_secret)
    except ValueError as error:
        parser.error(str(error))
    args.output.write_bytes(text.encode("utf-8"))
    print(f"{args.output} ({len(text.encode())} bytes)")


if __name__ == "__main__":
    main()
