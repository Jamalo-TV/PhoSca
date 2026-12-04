from xml.etree import ElementTree  # nosec B405

from PIL import Image


def primary_frame_policy(image: Image.Image) -> str:
    """Accept one page image, including composite and HDR still images."""
    if image.format == "PSD":
        return "merged_layers"
    frames = int(getattr(image, "n_frames", 1))
    if frames == 1:
        return "single_frame"
    if image.format == "MPO":
        entries = image.mpinfo[0xB002]  # Pillow decodes the MP Index when it opens the container.
        attributes = [entry["Attribute"] for entry in entries]
        thumbnails = {"Large Thumbnail (VGA Equivalent)", "Large Thumbnail (Full HD Equivalent)"}
        if (len(attributes) == frames and entries[0]["DataOffset"] == 0
                and attributes[0]["MPType"] == "Baseline MP Primary Image" and attributes[0]["DependentParentImageFlag"]
                and all(entry["DependentChildImageFlag"] and entry["MPType"] in thumbnails for entry in attributes[1:])):
            return "primary_with_thumbnail"
    # Pillow can expose the auxiliary gain map as the second frame of an MPO.
    if image.format == "MPO" and frames == 2:
        for marker, payload in getattr(image, "applist", ()):
            header, _, xmp = payload.partition(b"\x00")
            if marker != "APP1" or header != b"http://ns.adobe.com/xap/1.0/":
                continue
            try:
                markup = xmp.decode("utf-8")
                # Reject DTDs before parsing XMP to prevent custom entity expansion.
                if "<!DOCTYPE" in markup:
                    continue
                root = ElementTree.fromstring(markup)  # nosec B314
            except (UnicodeDecodeError, ElementTree.ParseError):
                continue
            item = "{http://ns.google.com/photos/1.0/container/}Item"
            semantic = "{http://ns.google.com/photos/1.0/container/item/}Semantic"
            if [entry.get(semantic) for entry in root.iter(item)][:2] == ["Primary", "GainMap"]:
                return "hdr_gain_map_base"
    raise ValueError("multi-frame images are not supported")
