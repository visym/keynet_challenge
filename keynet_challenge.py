import vipy
import qrcode
from PIL import Image
from PIL import ImageFont
from PIL import ImageDraw
import numpy as np
import keynet.mnist
import keynet.system


def _qrcode(url):
    qr = qrcode.QRCode(version=None,
                       error_correction=qrcode.constants.ERROR_CORRECT_L,
                       box_size=1,
                       border=3) 
    qr.add_data(url)
    img = qr.make_image(fill_color="white", back_color="black", fit=True)  
    return vipy.image.Image(array=np.array(np.float32(img)), colorspace='float')


def _text(im, text):
    imp = im.pil()
    draw = ImageDraw.Draw(imp)
    font = ImageFont.truetype("Verdana", 10)
    draw.fontmode = "1" 
    draw.text((0, 0), text, (255, 255, 255), font=font)
    return vipy.image.Image(array=np.array(imp).astype(np.float32), colorspace='float')


def make_challenge_image_1x28x28():
    np.random.seed(42+28*28)
    img_fg = _qrcode('bit.ly/39oovi8').zeropadlike(28,28).mat2gray().rgb().array()
    img_bg = vipy.calibration.bayer(dx=1,dy=1,M=7,N=7)
    return vipy.image.Image(array=np.uint8(0.7*np.float32(img_fg) + 0.3*255*np.float32(img_bg))).mat2gray().lum()


def make_challenge_image_3x224x224():
    np.random.seed(42+3*224*224)
    img_fg = _qrcode('http://visym.com').mindim(128, interp='nearest').zeropadlike(224, 224).rgb().array()
    img_bg = vipy.image.Image(array=vipy.calibration.color_checkerboard(8, 8, 28, 28), colorspace='rgb').array()
    return vipy.image.Image(array=np.uint8(0.6*np.float32(img_fg) + 0.4*np.float32(img_bg)))    
    

def public_keyed_lenet():
    net = keynet.mnist.LeNet_AvgPool()
    (sensor, knet) = keynet.system.StochasticKeynet((1,28,28), net, alpha=1, beta=2.0, do_output_encryption=False)
    im_public = sensor.fromimage(make_challenge_image_1x28x28()).encrypt().image().mat2gray().greyscale()    
    return (im_public, knet.public())


def save_public_keyed_lenet():
    (im_public, knet) = public_keyed_lenet()
    return vipy.util.save( (im_public, knet), 'keynet_challenge_28x28.pkl')


