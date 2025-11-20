from utils.model import train, predict

def main():
    text = "BAC"

    model, strings, transforms, device = train()
    predict(model=model, transform=transforms, text=text, strings=strings)


if __name__ == '__main__':
    main()