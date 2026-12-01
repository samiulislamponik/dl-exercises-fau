from pattern import Checker, Circle, Spectrum
from generator import ImageGenerator



if __name__ == "__main__":
    # checker_obj = Checker(resolution=4, tile_size=1)
    # checker_obj.draw()
    # checker_obj.show()

    # circle_obj = Circle(resolution=200, radius=4, position=(16, 4))
    # circle_obj.draw()
    # circle_obj.show()

    specturm_obj = Spectrum(resolution=4)
    specturm_obj.draw()
    specturm_obj.show()

    # generator_obj = ImageGenerator(file_path='./exercise_data/', label_path='./Labels.json',
    #                                batch_size=12, image_size=[32, 32, 3],
    #                                rotation=True, mirroring=True, shuffle=True)
    # generator_obj.show()