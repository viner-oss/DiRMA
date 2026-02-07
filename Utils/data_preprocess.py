import cv2
import numpy as np
from PIL import Image

class AutoCrop(object):
    def __init__(self, size, threshold=30, pad=0):
        self.size = size
        self.threshold = threshold
        self.pad = pad

    def __call__(self, img):
        if isinstance(img, Image.Image):
            img_np = np.array(img)
        else:
            img_np = img

        if len(img_np.shape) == 3:
            gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)
        else:
            gray = img_np

        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        _, thresh = cv2.threshold(blurred, self.threshold, 255, cv2.THRESH_BINARY)

        kernel = np.ones((3, 3), np.uint8)
        thresh = cv2.erode(thresh, kernel, iterations=2)

        cnts, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        if cnts:
            c = max(cnts, key=cv2.contourArea)
            x, y, w, h = cv2.boundingRect(c)

            x = max(0, x - self.pad)
            y = max(0, y - self.pad)
            w = min(w + 2 * self.pad, img_np.shape[1] - x)
            h = min(h + 2 * self.pad, img_np.shape[0] - y)

            if w > 0 and h > 0:
                img_crop = img_np[y:y + h, x:x + w]
            else:
                img_crop = img_np
        else:
            img_crop = img_np

        h_c, w_c = img_crop.shape[:2]
        max_dim = max(h_c, w_c)

        delta_w = max_dim - w_c
        delta_h = max_dim - h_c
        top, bottom = delta_h // 2, delta_h - (delta_h // 2)
        left, right = delta_w // 2, delta_w - (delta_w // 2)

        img_padded = cv2.copyMakeBorder(img_crop, top, bottom, left, right, cv2.BORDER_CONSTANT, value=[0, 0, 0])

        img_pil = Image.fromarray(img_padded)
        return img_pil.resize((self.size, self.size), Image.BILINEAR)