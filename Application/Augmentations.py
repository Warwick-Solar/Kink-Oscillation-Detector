import numpy as np

def augment(data):
    data = rand_rotate90(data)
    data = random_flip(data)
    # data = random_crop(data)
    return data

def rand_rotate90(data):
    k = np.random.randint(low=0, high=4)
    data = np.rot90(data, k=k, axes=(2, 3))
    return data.copy()

def random_flip(data):
    # Random horizontal flip
    if np.random.rand() < 0.5:
        data = np.flip(data, axis=3)  # Flip width axis (W)

    # Random vertical flip
    if np.random.rand() < 0.5:
        data = np.flip(data, axis=2)  # Flip height axis (H)
    return data.copy()

def random_crop(data):
    if np.random.rand() < 0.5:
        data = random_corner_crop(data)
    else:
        data = random_center_crop(data)
    return data

def random_corner_crop(data):
    scale = np.random.uniform(0.7, 0.9)
    H, W = data.shape[2:4]
    h_new, w_new = (int(H * scale), int(W * scale))

    if np.random.rand() < 0.5:
        x = np.random.choice([0, H-1]) 
        y = np.random.choice([0, W-1]) 

        if x == 0:
            x1 = x
            x2 = x + h_new
        else:
            x1 = x - h_new
            x2 = x

        if y == 0:
            y1 = y
            y2 = y + w_new
        else:
            y1 = y - w_new
            y2 = y

        data = data[:,:, x1:x2, y1:y2]
    
    return data

def random_center_crop(data):
    scale = np.random.uniform(0.7, 0.9)
    H, W = data.shape[2:4]
    width = min(int(0.5 * H * scale), int(0.5 * W * scale))

    if np.random.rand() < 0.5:
        x = int(H / 2)
        y = int(W / 2)
        
        data = data[:, :, x-width:x+width, y-width:y+width]