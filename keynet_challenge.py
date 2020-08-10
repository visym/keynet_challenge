import vipy
import qrcode
from PIL import Image
from PIL import ImageFont
from PIL import ImageDraw
import numpy as np
import keynet.mnist
import keynet.system
import torch


def _qrcode(url):
    qr = qrcode.QRCode(version=None,
                       error_correction=qrcode.constants.ERROR_CORRECT_L,
                       box_size=1,
                       border=3) 
    qr.add_data(url)
    img = qr.make_image(fill_color="white", back_color="black", fit=True)  
    return vipy.image.Image(array=np.array(np.float32(img)), colorspace='float')


def _random_seed(seed=42+28*28):
    """Reproducibility"""
    torch.manual_seed(seed)
    np.random.seed(seed)
    

def _text(im, text):
    imp = im.pil()
    draw = ImageDraw.Draw(imp)
    font = ImageFont.truetype("Verdana", 10)
    draw.fontmode = "1" 
    draw.text((0, 0), text, (255, 255, 255), font=font)
    return vipy.image.Image(array=np.array(imp).astype(np.float32), colorspace='float')


def make_challenge_image_1x28x28():
    _random_seed()
    img_fg = _qrcode('bit.ly/39oovi8').zeropadlike(28,28).mat2gray().rgb().array()
    img_bg = vipy.calibration.bayer(dx=1,dy=1,M=7,N=7)
    return vipy.image.Image(array=np.uint8(0.7*np.float32(img_fg) + 0.3*255*np.float32(img_bg))).mat2gray().lum()


def make_challenge_image_3x224x224():
    _random_seed()
    img_fg = _qrcode('bit.ly/2xa7hbl').mindim(128, interp='nearest').zeropadlike(224, 224).rgb().array()
    img_bg = vipy.image.Image(array=vipy.calibration.color_checkerboard(8, 8, 28, 28), colorspace='rgb').array()
    return vipy.image.Image(array=np.uint8(0.6*np.float32(img_fg) + 0.4*np.float32(img_bg)))    
    

def lenet_challenge():
    _random_seed()
    im = make_challenge_image_1x28x28()    
    net = keynet.mnist.LeNet_AvgPool()
    (sensor, knet) = keynet.system.Keynet((1,28,28), net,
                                          global_geometric='permutation',
                                          local_photometric='uniform_random_affine', beta=500.0, gamma=500.0, blocksize=4,
                                          do_output_encryption=False)
    (outfile, imagekey) = sensor.fromimage(im).encrypt().save(outfile='keynet_challenge_lenet_10AUG20.png')
    
    im_answer = sensor.load(outfile, imagekey).asimage().lum() 
    print(im_answer.saveas('keynet_challenge_lenet_answer.png'))           
    print(vipy.util.save( (im, sensor, knet, net, imagekey, im_answer), 'keynet_challenge_lenet_answer_10AUG20.pkl'))

    knet = knet.public()
    ksensor = keynet.system.PublicKeyedSensor((1,28,28))
    print(vipy.util.save((ksensor, knet), 'keynet_challenge_lenet_10AUG20.pkl'))
    print(outfile)

    
def vgg16_challenge():
    _random_seed()

    inshape = (3,224,224)
    im = make_challenge_image_3x224x224()    
    net = None
    (sensor, knet) = keynet.system.Keynet(inshape, net=None, tileshape=(224//8, 224//8), blocksize=224//8,
                                          global_geometric='hierarchical_permutation', hierarchical_blockshape=(2,2), hierarchical_permute_at_level=(0,1,2,3),
                                          global_photometric='blockwise_constant_bias',
                                          local_geometric='givens_orthogonal', alpha=224//8, 
                                          local_photometric='uniform_random_affine', beta=10.0, gamma=100.0, 
                                          do_output_encryption=False,
                                          memoryorder='block')
    
    (outfile, imagekey) = sensor.fromimage(im).encrypt().save(outfile='keynet_challenge_vgg16.png')
    
    im_answer = sensor.load(outfile, imagekey).asimage().rgb() 
    print(im_answer.saveas('keynet_challenge_vgg16_answer.png'))           
    print(vipy.util.save( (im, sensor, knet, net, imagekey, im_answer), 'keynet_challenge_vgg16_answer.pkl'))

    #knet = knet.public()    
    print(vipy.util.save(knet, 'keynet_challenge_vgg16.pkl'))
    print(outfile)

