import numpy as np
import matplotlib.pyplot as plt

class Checker:

    def __init__(self, resolution: int, tile_size: int):
        self.resolution = resolution
        self.tile_size = tile_size
        self.output = None

    def draw(self):
        # Defining the tile
        black_pixel  = np.zeros((self.tile_size, self.tile_size), dtype=int)
        white_pixel = np.ones((self.tile_size, self.tile_size), dtype=int)
        # Creating the unit tile block
        black_white = np.concat((black_pixel, white_pixel), axis=1)
        white_black = np.concat((white_pixel, black_pixel), axis=1)
        tile_block = np.concat((black_white, white_black), axis=0)

        # Scaling based on resolution
        if self.resolution % (2 * self.tile_size) == 0:
            number_of_repeat = self.resolution // (2 * self.tile_size)
            self.output = np.tile(tile_block, (number_of_repeat, number_of_repeat))
            return self.output.copy()


    def show(self):
        plt.imshow(self.output, cmap='gray')
        plt.show()




class Circle:

    def __init__(self, resolution: int, radius: int, position: tuple):
        self.resolution = resolution
        self.radius = radius
        self.position = position
        self.output = None


    def draw(self):
        binary_img = np.zeros((self.resolution, self.resolution))
        coordinate_points = np.arange(self.resolution)
        xv, yv = np.meshgrid(coordinate_points, coordinate_points)
        circle_ = (xv - self.position[0])**2 + (yv - self.position[1])**2 <= self.radius**2
        binary_img[circle_] = 1
        self.output = binary_img
        return self.output.copy()


    def show(self):
        plt.imshow(self.output, cmap='gray')
        plt.show()



class Spectrum:

    def __init__(self, resolution: int):
        self.resolution = resolution
        self.output = None

    def draw(self):

        # spread the values min to max 
        pixels_ = np.linspace(0, 1, self.resolution)
        red_tile = np.tile(pixels_, (self.resolution, 1))
        green_tile = red_tile.T
        blue_tile = 1 - red_tile
        self.output = np.stack((red_tile, green_tile, blue_tile), axis=-1)
        return self.output.copy()
    
    def show(self):
        plt.imshow(self.output)
        plt.show()