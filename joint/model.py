"""Identical deployed three-band ORM with training-only component access."""
from original_model import MultibandEnhancer


class ORM(MultibandEnhancer):
    def __init__(self):
        super().__init__()
        self.head[-1].register_forward_hook(self._capture)

    def _capture(self,module,inputs,output):
        self.coarse=output.detach().float()

    def forward(self, image, components=False):
        color,detail=self.corrections(image)
        output=image+color+detail
        return (output,color,detail) if components else output
