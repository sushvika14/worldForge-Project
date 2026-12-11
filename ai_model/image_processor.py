import cv2

# Load warehouse image
image = cv2.imread("sample_images/warehouse.jpg")

if image is None:
    print("Image not found!")
else:
    print("Original Image Shape:", image.shape)

    # Resize image
    resized_image = cv2.resize(image, (128, 128))

    print("Resized Image Shape:", resized_image.shape)

    # Save processed image
    cv2.imwrite("sample_images/warehouse_resized.jpg", resized_image)

    print("Image processed successfully!")