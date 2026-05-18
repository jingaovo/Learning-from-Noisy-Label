import matplotlib.pyplot as plt
import torchvision
import json


def run_labeling_session(num_images=10, filename="human_labels.json"):
    """
    This tool allows the user to manually label a subset of CIFAR-10 images.
    Results are saved to a JSON file for use in the notebook.
    """
    dataset = torchvision.datasets.CIFAR10(root='./data', train=True,
                                           download=True)
    classes = dataset.classes
    
    print("\n--- CIFAR-10 Human Annotation Tool ---")
    print("Classes: " + ", ".join([f"{i}:{c}" for i, c in enumerate(classes)]))
    print(f"Goal: Label {num_images} images. Enter the number for the correct label.")
    
    results = []
    
    # Show images and get labels
    for i in range(num_images):
        img, true_label = dataset[i]
        
        # Display image
        plt.figure(figsize=(2, 2))
        plt.imshow(img)
        plt.title(f"Image {i}: Label?")
        plt.axis('off')
        plt.show(block=False)
        plt.pause(0.1)
        
        while True:
            try:
                ans = input(f"Image {i} Label [0-9]: ")
                label = int(ans)
                if 0 <= label <= 9:
                    # Store indices and labels
                    results.append({
                        "index": i,
                        "human_label": label,
                        "true_label": true_label
                    })
                    break
                else:
                    print("Please enter a number between 0 and 9.")
            except ValueError:
                print("Invalid input. Enter a number.")
  
        plt.close()
       
    # Save to file
    with open(filename, 'w') as f:
        json.dump(results, f)
       
    print(f"\nAnnotation Session Complete! Data saved to {filename}")
    return results


if __name__ == "__main__":
    # Run: python mylibs/annotator.py to generate the dataset
    run_labeling_session(num_images=20)
