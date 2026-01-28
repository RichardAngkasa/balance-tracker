from dataclasses import dataclass
import mss
import numpy as np
import cv2
import pytesseract

@dataclass
class ScreenArea:
    top: int
    left: int
    width: int
    height: int


def get_balance_from_screen(area: ScreenArea):
    with mss.mss() as sct:
        monitor = {
            "top": area.top, 
            "left": area.left, 
            "width": area.width, 
            "height": area.height
        }

        screenshot = sct.grab(monitor)
        img = np.array(screenshot)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)#dibikin hitem putih
        _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU) #di kontrast in lgi
        img_resized = cv2.resize(thresh, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC) #ukuran x2

        custom_config = r'--oem 3 --psm 7 -c tessedit_char_whitelist=0123456789.'#config buat ambil number aj
        raw_text = pytesseract.image_to_string(img_resized, config=custom_config)

        try:
            clean_text = raw_text.strip()
            return float(clean_text) if clean_text else None #kembalikan nilai

        except ValueError:
            return None