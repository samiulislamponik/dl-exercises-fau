import os.path
import json
import scipy.misc
import numpy as np
import matplotlib.pyplot as plt
from skimage.transform import resize

# In this exercise task you will implement an image generator. Generator objects in python are defined as having a next function.
# This next function returns the next generated object. In our case it returns the input of a neural network each time it gets called.
# This input consists of a batch of images and its corresponding labels.
class ImageGenerator:
    def __init__(self, file_path: str, label_path: str, batch_size: int, image_size: list[int], rotation=False, mirroring=False, shuffle=False):
        # Define all members of your generator class object as global members here.
        # These need to include:
        # the batch size
        # the image size
        # flags for different augmentations and whether the data should be shuffled for each epoch
        # Also depending on the size of your data-set you can consider loading all images into memory here already.
        # The labels are stored in json format and can be directly loaded as dictionary.
        # Note that the file names correspond to the dicts of the label dictionary.

        self.class_dict = {0: 'airplane', 1: 'automobile', 2: 'bird', 3: 'cat', 4: 'deer', 5: 'dog', 6: 'frog',
                           7: 'horse', 8: 'ship', 9: 'truck'}

        self.file_path = file_path
        self.label_path = label_path
        self.batch_size = batch_size
        self.image_size = image_size
        self.rotation = rotation
        self.mirroring = mirroring
        self.shuffle = shuffle

        # Loading the labels from the json file
        with open(self.label_path, 'r') as f:
            self.labels = json.load(f)

        # The keys of the dictionary are the image names
        self.image_names = list(self.labels.keys())
        self.number_of_images = len(self.image_names)

        # Order in which we go through the images: [0, 1, 2, ..., 99]
        self.indices = np.arange(self.number_of_images)
        if self.shuffle:
            np.random.shuffle(self.indices)

        # Position of the next image to read, and the current epoch number
        self.current_index = 0
        self.epoch = 0


    def next(self):
        # This function creates a batch of images and corresponding labels and returns them.
        # In this context a "batch" of images just means a bunch, say 10 images that are forwarded at once.
        # Note that your amount of total data might not be divisible without remainder with the batch_size.
        # Think about how to handle such cases

        # Starting a new epoch if we already went through all images
        if self.current_index >= self.number_of_images:
            self.epoch += 1
            self.current_index = 0
            if self.shuffle:
                np.random.shuffle(self.indices)

        # Selecting the indices for this batch
        start = self.current_index
        end = start + self.batch_size
        batch_indices = self.indices[start:end]

        # If the last batch is smaller, fill it with images from the beginning
        if end > self.number_of_images:
            number_of_missing = end - self.number_of_images
            batch_indices = np.concatenate((batch_indices, self.indices[:number_of_missing]))

        self.current_index = end

        # Loading the images and labels of this batch
        images = []
        labels = []
        for index in batch_indices:
            image_name = self.image_names[index]
            image = np.load(os.path.join(self.file_path, image_name + '.npy'))

            # Resizing only if the image does not have the wanted size
            if image.shape != tuple(self.image_size):
                image = resize(image, self.image_size)

            image = self.augment(image)

            images.append(image)
            labels.append(self.labels[image_name])

        images = np.array(images)
        labels = np.array(labels, dtype=int)
        return images, labels

    def augment(self, img):
        
        if self.mirroring:
            if np.random.rand() < 0.5:
                img = np.fliplr(img)
            if np.random.rand() < 0.5:
                img = np.flipud(img)

        if self.rotation:
            number_of_rotations = np.random.choice([1, 2, 3])
            img = np.rot90(img, k=number_of_rotations)

        return img

    def current_epoch(self):
        return self.epoch

    def class_name(self, x):
        return self.class_dict[x]

    def show(self):
       
        images, labels = self.next()

        number_of_columns = 3
        number_of_rows = int(np.ceil(self.batch_size / number_of_columns))

        fig = plt.figure(figsize=(number_of_columns * 2, number_of_rows * 2))
        for i in range(self.batch_size):
            ax = fig.add_subplot(number_of_rows, number_of_columns, i + 1)
            ax.imshow(images[i])
            ax.set_title(self.class_name(labels[i]))
            ax.axis('off')

        plt.tight_layout()
        plt.show()
