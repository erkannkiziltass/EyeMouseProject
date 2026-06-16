"""
MPIIGaze Dataset Veri Yükleme Modülü
Normalized .mat dosyalarından göz patch görüntülerini ve gaze etiketlerini yükler.
"""

import os
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from scipy.io import loadmat
import h5py

from config import (
    NORMALIZED_DATA_DIR, PARTICIPANT_IDS, NUM_PARTICIPANTS,
    EYE_PATCH_WIDTH, EYE_PATCH_HEIGHT, BATCH_SIZE, TRAIN_SPLIT
)


class MPIIGazeDataset(Dataset):
    """
    MPIIGaze Normalized verisini PyTorch Dataset olarak sunar.
    Her örnek: (eye_patch, gaze_direction) çiftidir.
      - eye_patch: 1×36×60 grayscale tensor
      - gaze_direction: 2D (theta, phi) tensor
    """

    def __init__(self, images, labels, transform=None):
        """
        Args:
            images: numpy array (N, 36, 60) - göz patch görüntüleri
            labels: numpy array (N, 2) - gaze yönleri (theta, phi)
            transform: opsiyonel dönüşüm fonksiyonu
        """
        self.images = images
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        image = self.images[idx].astype(np.float32)
        label = self.labels[idx].astype(np.float32)

        # Normalize: [0, 255] -> [0, 1]
        if image.max() > 1.0:
            image = image / 255.0

        # Channel dimension ekle: (36, 60) -> (1, 36, 60)
        if len(image.shape) == 2:
            image = np.expand_dims(image, axis=0)

        image = torch.from_numpy(image)
        label = torch.from_numpy(label)

        if self.transform:
            image = self.transform(image)

        return image, label


def load_mat_file(filepath):
    """
    .mat dosyasını yükler. Hem v5 hem v7.3 formatını destekler.

    Returns:
        data dict veya None
    """
    try:
        # Önce scipy ile dene (v5 format)
        data = loadmat(filepath, squeeze_me=True)
        return data
    except NotImplementedError:
        # v7.3 format - h5py ile aç
        try:
            data = {}
            with h5py.File(filepath, 'r') as f:
                for key in f.keys():
                    data[key] = np.array(f[key])
            return data
        except Exception as e:
            print(f"Hata: {filepath} okunamadı: {e}")
            return None
    except Exception as e:
        print(f"Hata: {filepath} okunamadı: {e}")
        return None


def extract_normalized_data(participant_dir):
    """
    Bir katılımcının Normalized klasöründeki tüm day*.mat dosyalarından
    göz patchlerini ve gaze etiketlerini çıkarır.

    Args:
        participant_dir: Katılımcı dizin yolu (örn: .../Normalized/p00)

    Returns:
        images: numpy array (N, 36, 60)
        labels: numpy array (N, 2) - (theta, phi)
    """
    all_images = []
    all_labels = []

    # Day dosyalarını sırala
    mat_files = sorted([f for f in os.listdir(participant_dir) if f.endswith('.mat')])

    for mat_file in mat_files:
        filepath = os.path.join(participant_dir, mat_file)
        data = load_mat_file(filepath)

        if data is None:
            continue

        try:
            if 'data' in data:
                raw_data = data['data']
                
                # Helper to unpack MATLAB structures properly
                def safe_unpack(arr):
                    if isinstance(arr, np.ndarray):
                        if arr.ndim == 0:
                            return arr.item()
                        elif arr.ndim >= 2 and arr.shape[:2] == (1, 1):
                            return arr[0, 0]
                        elif arr.ndim >= 1 and arr.shape[0] == 1:
                            return arr[0]
                    return arr

                # MPIIGaze normalized .mat yapısı (struct array):
                if hasattr(raw_data, 'dtype') and raw_data.dtype.names is not None and 'right' in raw_data.dtype.names:
                    for side in ['right', 'left']:
                        if side in raw_data.dtype.names:
                            side_data = safe_unpack(raw_data[side])
                            if hasattr(side_data, 'dtype') and side_data.dtype.names is not None:
                                if 'image' in side_data.dtype.names and 'gaze' in side_data.dtype.names:
                                    images = safe_unpack(side_data['image'])
                                    gaze = safe_unpack(side_data['gaze'])
                                    
                                    if hasattr(images, 'ndim') and images.ndim == 3 and images.shape[1:] == (EYE_PATCH_HEIGHT, EYE_PATCH_WIDTH):
                                        all_images.append(images)
                                        
                                        # gaze (N, 3) formatındaysa (x,y,z) -> (theta, phi) dönüştür
                                        if hasattr(gaze, 'shape') and len(gaze.shape) > 1 and gaze.shape[1] == 3:
                                            x, y, z = gaze[:,0], gaze[:,1], gaze[:,2]
                                            theta = np.arcsin(-y)
                                            phi = np.arctan2(-x, -z)
                                            gaze_2d = np.stack([theta, phi], axis=1)
                                            all_labels.append(gaze_2d)
                                        else:
                                            all_labels.append(gaze[:, :2])

            elif 'image' in data and 'gaze' in data:
                # Alternatif format
                images = np.array(data['image'])
                gaze = np.array(data['gaze'])

                if images.ndim == 2:
                    images = images.reshape(-1, EYE_PATCH_HEIGHT, EYE_PATCH_WIDTH)

                if gaze.ndim == 1:
                    gaze = gaze.reshape(1, -1)

                # Sadece theta, phi al
                gaze_2d = gaze[:, :2] if gaze.shape[1] > 2 else gaze

                all_images.append(images)
                all_labels.append(gaze_2d)

        except Exception as e:
            print(f"  Veri çıkarma hatası {mat_file}: {e}")
            continue

    if len(all_images) == 0:
        return np.array([]), np.array([])

    images = np.concatenate(all_images, axis=0)
    labels = np.concatenate(all_labels, axis=0)

    return images, labels


def load_all_participants(participant_ids=None, max_samples_per_person=None):
    """
    Tüm katılımcıların verilerini yükler.

    Args:
        participant_ids: Yüklenecek katılımcı ID listesi (None = hepsi)
        max_samples_per_person: Kişi başı maksimum örnek (None = sınırsız)

    Returns:
        all_images: numpy array (N, 36, 60)
        all_labels: numpy array (N, 2)
    """
    if participant_ids is None:
        participant_ids = PARTICIPANT_IDS

    all_images = []
    all_labels = []

    print("=" * 60)
    print("MPIIGaze Dataset Yükleniyor...")
    print("=" * 60)

    for pid in participant_ids:
        participant_dir = os.path.join(NORMALIZED_DATA_DIR, pid)

        if not os.path.exists(participant_dir):
            print(f"  UYARI: {pid} dizini bulunamadı, atlanıyor.")
            continue

        print(f"\n  Katılımcı: {pid}")
        images, labels = extract_normalized_data(participant_dir)

        if len(images) == 0:
            print(f"    Veri bulunamadı!")
            continue

        # Maksimum örnek sınırla
        if max_samples_per_person and len(images) > max_samples_per_person:
            indices = np.random.choice(len(images), max_samples_per_person, replace=False)
            images = images[indices]
            labels = labels[indices]

        print(f"    {len(images)} örnek yüklendi")
        print(f"    Görüntü boyutu: {images.shape}")
        print(f"    Gaze aralığı: theta=[{labels[:, 0].min():.3f}, {labels[:, 0].max():.3f}], "
              f"phi=[{labels[:, 1].min():.3f}, {labels[:, 1].max():.3f}]")

        all_images.append(images)
        all_labels.append(labels)

    if len(all_images) == 0:
        raise ValueError("Hiç veri yüklenemedi! Dataset yolunu kontrol edin.")

    images = np.concatenate(all_images, axis=0)
    labels = np.concatenate(all_labels, axis=0)

    print(f"\n{'=' * 60}")
    print(f"Toplam: {len(images)} örnek yüklendi")
    print(f"Görüntü boyutu: {images.shape}")
    print(f"Etiket boyutu: {labels.shape}")
    print(f"{'=' * 60}")

    return images, labels


def create_data_loaders(images, labels, batch_size=BATCH_SIZE, train_split=TRAIN_SPLIT):
    """
    Eğitim ve doğrulama DataLoader'ları oluşturur.

    Args:
        images: numpy array (N, 36, 60)
        labels: numpy array (N, 2)
        batch_size: mini-batch boyutu
        train_split: eğitim oranı

    Returns:
        train_loader, val_loader
    """
    # Verileri karıştır
    n_samples = len(images)
    indices = np.random.permutation(n_samples)

    split_idx = int(n_samples * train_split)
    train_indices = indices[:split_idx]
    val_indices = indices[split_idx:]

    train_images = images[train_indices]
    train_labels = labels[train_indices]
    val_images = images[val_indices]
    val_labels = labels[val_indices]

    print(f"\nEğitim seti: {len(train_images)} örnek")
    print(f"Doğrulama seti: {len(val_images)} örnek")

    train_dataset = MPIIGazeDataset(train_images, train_labels)
    val_dataset = MPIIGazeDataset(val_images, val_labels)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,  # Windows uyumluluğu için 0
        pin_memory=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=True
    )

    return train_loader, val_loader


if __name__ == "__main__":
    # Test: Veri yükleme
    print("Veri yükleme testi başlıyor...\n")

    # İlk 3 katılımcı ile test
    images, labels = load_all_participants(
        participant_ids=["p00", "p01", "p02"],
        max_samples_per_person=1000
    )

    train_loader, val_loader = create_data_loaders(images, labels)

    # İlk batch'i göster
    for batch_images, batch_labels in train_loader:
        print(f"\nBatch boyutu: {batch_images.shape}")
        print(f"Label boyutu: {batch_labels.shape}")
        print(f"Görüntü değer aralığı: [{batch_images.min():.3f}, {batch_images.max():.3f}]")
        print(f"İlk 5 gaze etiketi:\n{batch_labels[:5]}")
        break

    print("\nVeri yükleme testi başarılı!")
