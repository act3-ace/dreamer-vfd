'''Unit tests'''
import unittest
import numpy as np
import .utils as utils
from PIL import Image


class Testing(unittest.TestCase):
    '''class docstring for testing class'''
    def __init__(self, methodName: str = ...) -> None:
        """test class init function docstring"""
        super().__init__(methodName)
        self.image_location = "./test/data/4.png"

    def test_0_transform_image(self):
        """test transform image function docstring"""
        pic_array = utils.transform_image(self.image_location)
        self.assertEqual(pic_array.shape, (1, 28, 28))

    def test_1_get_rgba_array(self):
        """test get_rgba_array function docstring"""
        image = Image.open(self.image_location, 'r')
        image_data = ','.join(map(str, list(image.getdata())))
        image_data = image_data.replace('(', '').replace(')', '')
        rgba_array = utils.get_rgba_array(image_data)
        self.assertEqual(rgba_array.shape, (58800, 4))

    def test_2_transform_image_array(self):
        """test transform_image_array docstring"""
        im = Image.open(self.image_location)
        data = np.asarray(im.convert("RGBA"))
        transformed_array = utils.transform_image_array(data)
        self.assertEqual(transformed_array.shape, (1, 28, 28, 1))

if __name__ == '__main__':
    unittest.main(verbosity=10)
