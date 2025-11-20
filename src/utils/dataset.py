import random

from PIL import ImageFont, ImageDraw, Image
from torch.utils.data import Dataset


class StringImageDataset(Dataset):
    def __init__(self, strings, size=28, length=2000, transform=None):
        self.strings = strings
        self.size = size
        self.length = length
        self.transform = transform

        try:
            self.font = ImageFont.truetype("arial.ttf", 18)
        except Exception:
            self.font = ImageFont.load_default()

    def __len__(self):
        return self.length

    def _draw_string(self, text):
        img = Image.new("L", (self.size, self.size), color=255)
        draw = ImageDraw.Draw(img)

        x = random.randint(0, 5)
        y = random.randint(0, 5)
        draw.text((x, y), text, fill=0, font=self.font)

        return img

    def __getitem__(self, idx):
        label = random.randint(0, len(self.strings) - 1)
        text = self.strings[label]
        img = self._draw_string(text)

        if self.transform:
            img = self.transform(img)

        return img, label


def main():

    string = StringImageDataset(strings=["a", "b", "c"])

    string[90][0].show()



if __name__ == '__main__':
    main()