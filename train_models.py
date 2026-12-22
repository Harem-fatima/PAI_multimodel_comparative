"""Run this to train all models again and save them."""
from service import NAMES, train_and_save

if __name__ == "__main__":
    for name in NAMES:
        print("Training", name)
        train_and_save(name)
    print("Saved in backend/saved_models")
