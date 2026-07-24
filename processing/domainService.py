from __future__ import annotations

import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))

import numpy as np
from skimage.measure import label
from core.segmentationContainer import SegmentationContainer


class DomainService:

    def __init__(self, segmentation_container: SegmentationContainer, seed = 42):
        self.ising = segmentation_container
        self.seed = seed
        self.binary_images= self.extract_state_images()
        self.labeled_images= self.label_domains()
        self.colored_images= self.color_domains()
        self.domain_data= self.extract_domain_data()

    def extract_state_images(self):
        result = {}
        for state in range(self.ising.num_states):
            binary = np.zeros(self.ising.final_image.shape, dtype=np.uint8)
            binary[(self.ising.final_image == state) & self.ising.mask] = 1
            result[state] = binary
        return result

    def label_domains(self):
        result = {}
        for state, binary in self.binary_images.items():
            result[state] = label(binary, connectivity=2)
        return result

    def color_domains(self):
        rng = np.random.default_rng(self.seed)
        result = {}
        for state, labeled in self.labeled_images.items():
            height, width = labeled.shape
            rgb = np.zeros((height, width, 3), dtype=np.uint8)
            num_domains = labeled.max()
            colors = rng.integers(60, 255, size=(num_domains + 1, 3), dtype=np.uint8)
            colors[0] = (0, 0, 0)  #background
            for domain_id in range(1, num_domains + 1):
                rgb[labeled == domain_id] = colors[domain_id]
            result[state] = rgb
        return result
    
    def extract_domain_data(self) -> dict[int, dict]:
        result = {}
        for state, labeled in self.labeled_images.items():
            num_domains = labeled.max()
            result[state] = {}
            for domain_id in range(1, num_domains + 1):
                mask = labeled == domain_id
                coords = np.argwhere(mask)
                values = self.ising.original_image[mask]
                result[state][domain_id] = {
                    "coords": coords,
                    "values": values,
                }
        return result

    def get_data(self) -> dict:
        return {
            "original":      self.ising.original_image,
            "binary_images": self.binary_images,
            "labeled_images": self.labeled_images,
            "colored_images": self.colored_images,
            "num_domains":   {
                state: int(labeled.max())
                for state, labeled in self.labeled_images.items()
            },
            "domain_data": self.domain_data
        }

if __name__ == "__main__":
    from pathlib import Path
    import cv2
    import matplotlib.pyplot as plt

    from processing.corrector import Corrector
    from processing.graphCutsService import GraphCutsService

    # ── Parametros ────────────────────────────────────────────────
    NUM_STATES = 3
    LAMBDA_VALUE = 0.06
    SIGMA = None
    NUM_ITERATIONS = -1
    NUMBER_GAUSSIANS_PER_STATE = 5

    repo = Path(__file__).resolve().parents[1]
    image_path = repo / "009_XMCD_Ni.tif"
    output_dir = repo / "figuras_segmentacion"
    output_dir.mkdir(exist_ok=True)

    raw_image = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
    if raw_image is None:
        print(f"ERROR: No se pudo cargar '{image_path}'")
        raise SystemExit(1)

    # Correccion previa (iluminacion + stretch), igual que en la app.
    image = Corrector().apply_correction(raw_image, contrast=1.0, brightness=0)

    print("Iniciando Graph Cuts...")
    gc = GraphCutsService(
        num_states=NUM_STATES,
        lambda_value=LAMBDA_VALUE,
        sigma=SIGMA,
        num_iterations=NUM_ITERATIONS,
        number_gaussians_per_state=NUMBER_GAUSSIANS_PER_STATE
    )
    gc.run(image)
    print("Modelo completado. Calculando dominios...")

    service = DomainService(gc.getSegmentationContainer())
    data = service.get_data()

    # Una figura por estado: sin segmentar vs segmentado en dominios
    for state in range(NUM_STATES):
        binary = data["binary_images"][state]
        colored = data["colored_images"][state]
        num_domains = data["num_domains"][state]

        fig, axes = plt.subplots(1, 2, figsize=(11, 5))
        fig.suptitle(f"Segmentador de dominios — Estado {state + 1}",
                     fontsize=14, fontweight="bold")

        axes[0].imshow(binary, cmap="gray")
        axes[0].set_title("Sin segmentar")
        axes[0].axis("off")

        axes[1].imshow(colored)
        axes[1].set_title(f"Segmentado ({num_domains} dominios)")
        axes[1].axis("off")

        plt.tight_layout()
        save_path = output_dir / f"dominios_estado_{state + 1}.png"
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Guardada: {save_path}")

    plt.show()
