from cog import BasePredictor, Input, Path
from diffusers import StableDiffusionControlNetPipeline, ControlNetModel
import torch
import cv2
import numpy as np
from PIL import Image
import urllib.request
import os

# Lightweight background remover (U2Net)
import torch.hub


def remove_background(pil_image):
    # Load U2Net model (cached automatically)
    u2net = torch.hub.load("xuebinqin/U-2-Net", "u2net").eval()

    # Convert PIL to tensor
    img = np.array(pil_image)
    img = img / 255.0
    img = torch.tensor(img).float().permute(2, 0, 1).unsqueeze(0)

    with torch.no_grad():
        pred = u2net(img)[0][0]

    mask = pred.squeeze().cpu().numpy()
    mask = (mask - mask.min()) / (mask.max() - mask.min())
    mask = (mask * 255).astype(np.uint8)

    # Apply mask to original image
    img_rgba = pil_image.convert("RGBA")
    data = img_rgba.getdata()

    new_data = []
    for i, pixel in enumerate(data):
        alpha = mask[i // pil_image.width, i % pil_image.width]
        new_data.append((pixel[0], pixel[1], pixel[2], alpha))

    img_rgba.putdata(new_data)
    return img_rgba


class Predictor(BasePredictor):
    def setup(self):
        # Load ControlNet
        controlnet = ControlNetModel.from_pretrained(
            "lllyasviel/sd-controlnet-openpose",
            torch_dtype=torch.float16
        )

        # Load SD 1.5 with ControlNet
        self.pipe = StableDiffusionControlNetPipeline.from_pretrained(
            "runwayml/stable-diffusion-v1-5",
            controlnet=controlnet,
            torch_dtype=torch.float16
        ).to("cuda")

    def predict(
        self,
        prompt: str = Input(description="Text prompt for character generation"),
        pose_image: Path = Input(description="Pose image for ControlNet", default=None),
        steps: int = Input(description="Number of inference steps", default=20),
        guidance: float = Input(description="Classifier-free guidance scale", default=7.5),
    ) -> Path:

        # Load pose image if provided
        control_image = None
        if pose_image is not None:
            img = cv2.imread(str(pose_image))
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            control_image = Image.fromarray(img)

        # Run inference
        result = self.pipe(
            prompt,
            image=control_image,
            num_inference_steps=steps,
            guidance_scale=guidance,
        )

        image = result.images[0]

        # Remove background → transparent PNG
        image = remove_background(image)

        # Save output
        out_path = "/tmp/output.png"
        image.save(out_path)
        return Path(out_path)
