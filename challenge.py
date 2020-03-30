import qrcode
import keynet.system
from PIL import Image
from PIL import ImageFont
from PIL import ImageDraw



def qrcode(url):
    qr = qrcode.QRCode(version=None,
                       error_correction=qrcode.constants.ERROR_CORRECT_L,
                       box_size=1,
                       border=4) 
    qr.add_data(url)
    img = qr.make_image(fill_color="white", back_color="black", fit=True)  
    return vipy.image.Image(array=np.array(np.float32(img)), colorspace='float')


def text(im, text):
    imp = im.pil()
    draw = ImageDraw.Draw(imp)
    font = ImageFont.truetype("Verdana", 10)
    draw.fontmode = "1" 
    draw.text((0, 0), text, (255, 255, 255), font=font)
    return vipy.image.Image(array=np.array(imp).astype(np.float32), colorspace='float')


def make_challenge_32x32():
    pass

