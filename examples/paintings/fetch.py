"""Download the public-domain paintings used by examples/paintings/timeline.yaml (about 8 MB).

All three are from The Metropolitan Museum of Art's Open Access collection, released under CC0:
https://www.metmuseum.org/about-the-met/policies-and-documents/open-access
"""
import os
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
PAINTINGS = {
    # file name: (Met object id, image path, credit)
    "red_sunset.jpg": (436833, "ep/original/DT2557.jpg",
                       "Arkhyp Kuindzhi, Red Sunset, 1905-8"),
    "the_farrier.jpg": (437190, "ep/original/DP-21084-001.jpg",
                        "Aert van der Neer, The Farrier, early or mid-1650s"),
    "lake_squam.jpg": (11897, "ad/original/DT4564.jpg",
                       "William Trost Richards, Lake Squam from Red Hill, 1874"),
}


def main():
    out = os.path.join(HERE, "assets")
    os.makedirs(out, exist_ok=True)
    for name, (oid, path, credit) in PAINTINGS.items():
        dst = os.path.join(out, name)
        if os.path.exists(dst):
            print(f"have {name}")
            continue
        print(f"fetching {credit} (metmuseum.org/art/collection/search/{oid})")
        tmp = dst + ".part"
        urllib.request.urlretrieve(f"https://images.metmuseum.org/CRDImages/{path}", tmp)
        os.replace(tmp, dst)
    print("done")


if __name__ == "__main__":
    main()
