from pathlib import Path
from PIL import Image

OUTPUT_DIR = Path("data/outputs")


class DemoGenerator:

    def generate(self, style="noir"):

        folder_map = {
            "noir": "noir_lora",
            "fantasy": "fantasy_test",
            "cinematic": "noir_lora",
            "sci-fi": "fantasy_test",
            "anime": "fantasy_test",
            "western": "noir_test",
        }

        folder = OUTPUT_DIR / folder_map.get(style, "noir_test")

        gallery = []

        for i in range(4):
            img = folder / f"panel_{i:02d}.png"
            if img.exists():
                gallery.append(
                    (Image.open(img), f"Panel {i}")
                )

        grid = folder / "storyboard_grid.png"

        return gallery, grid