import cv2

def build_pyramid(image):

    layer1 = cv2.pyrDown(image)

    layer2 = cv2.pyrDown(layer1)

    return layer1, layer2