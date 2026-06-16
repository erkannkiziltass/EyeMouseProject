"""
Model Eğitim Scripti
MPIIGaze dataset üzerinde GazeNet modelini eğitir.
"""

import os
import sys
import time
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from datetime import datetime

# src dizinini path'e ekle
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import (
    BATCH_SIZE, LEARNING_RATE, NUM_EPOCHS, WEIGHT_DECAY,
    TRAIN_SPLIT, BEST_MODEL_PATH, MODEL_SAVE_DIR, PARTICIPANT_IDS
)
from data_loader import load_all_participants, create_data_loaders
from model import GazeNet, GazeNetImproved, angular_error


def train_one_epoch(model, train_loader, criterion, optimizer, device):
    """Bir epoch eğitim çalıştırır."""
    model.train()
    running_loss = 0.0
    running_error = 0.0
    n_batches = 0

    for batch_idx, (images, labels) in enumerate(train_loader):
        images = images.to(device)
        labels = labels.to(device)

        # İleri yayılım
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)

        # Geri yayılım
        loss.backward()
        optimizer.step()

        # Metrikleri topla
        running_loss += loss.item()
        with torch.no_grad():
            error = angular_error(outputs, labels)
            running_error += error.item()
        n_batches += 1

    avg_loss = running_loss / n_batches
    avg_error = running_error / n_batches

    return avg_loss, avg_error


def validate(model, val_loader, criterion, device):
    """Doğrulama seti üzerinde değerlendirme yapar."""
    model.eval()
    running_loss = 0.0
    running_error = 0.0
    n_batches = 0

    with torch.no_grad():
        for images, labels in val_loader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            running_loss += loss.item()
            error = angular_error(outputs, labels)
            running_error += error.item()
            n_batches += 1

    avg_loss = running_loss / n_batches
    avg_error = running_error / n_batches

    return avg_loss, avg_error


def train_model(use_improved=False, participant_ids=None, max_samples=None):
    """
    Ana eğitim fonksiyonu.

    Args:
        use_improved: True ise GazeNetImproved kullanılır
        participant_ids: Eğitimde kullanılacak katılımcılar
        max_samples: Kişi başı maksimum örnek
    """
    print("\n" + "=" * 70)
    print("  GÖZ BAKIŞ YÖNÜ TAHMİN MODELİ - EĞİTİM")
    print("=" * 70)

    # Cihaz seçimi
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"\n  GPU kullanılıyor: {torch.cuda.get_device_name(0)}")
    else:
        device = torch.device("cpu")
        print(f"\n  CPU kullanılıyor")

    # Veri yükleme
    print(f"\n  Veri yükleniyor...")
    start_time = time.time()

    images, labels = load_all_participants(
        participant_ids=participant_ids,
        max_samples_per_person=max_samples
    )

    load_time = time.time() - start_time
    print(f"  Veri yükleme süresi: {load_time:.1f} saniye")

    # DataLoader oluştur
    train_loader, val_loader = create_data_loaders(
        images, labels, batch_size=BATCH_SIZE, train_split=TRAIN_SPLIT
    )

    # Model oluştur
    if use_improved:
        model = GazeNetImproved()
        model_name = "GazeNetImproved"
    else:
        model = GazeNet()
        model_name = "GazeNet"

    model = model.to(device)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"\n  Model: {model_name}")
    print(f"  Parametre sayısı: {total_params:,}")

    # Loss, optimizer, scheduler
    criterion = nn.MSELoss()
    optimizer = optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=3
    )

    # Eğitim döngüsü
    best_val_error = float('inf')
    best_epoch = 0
    train_losses = []
    val_losses = []
    train_errors = []
    val_errors = []

    print(f"\n  Eğitim Başlıyor...")
    print(f"  Epoch sayısı: {NUM_EPOCHS}")
    print(f"  Batch boyutu: {BATCH_SIZE}")
    print(f"  Learning rate: {LEARNING_RATE}")
    print(f"  {'-' * 66}")
    print(f"  {'Epoch':>5} | {'Eğitim Loss':>12} | {'Doğr. Loss':>12} | "
          f"{'Eğitim Hata':>12} | {'Doğr. Hata':>12} | {'Süre':>6}")
    print(f"  {'-' * 66}")

    total_start = time.time()

    for epoch in range(1, NUM_EPOCHS + 1):
        epoch_start = time.time()

        # Eğitim
        train_loss, train_error = train_one_epoch(
            model, train_loader, criterion, optimizer, device
        )

        # Doğrulama
        val_loss, val_error = validate(model, val_loader, criterion, device)

        epoch_time = time.time() - epoch_start

        # Scheduler güncelle
        scheduler.step(val_loss)

        # Metrikleri kaydet
        train_losses.append(train_loss)
        val_losses.append(val_loss)
        train_errors.append(train_error)
        val_errors.append(val_error)

        # En iyi modeli kaydet
        is_best = val_error < best_val_error
        if is_best:
            best_val_error = val_error
            best_epoch = epoch
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_error': val_error,
                'val_loss': val_loss,
                'model_name': model_name,
            }, BEST_MODEL_PATH)

        # Epoch sonucunu yazdır
        best_marker = " *" if is_best else ""
        print(f"  {epoch:5d} | {train_loss:12.6f} | {val_loss:12.6f} | "
              f"{train_error:10.2f}° | {val_error:10.2f}° | {epoch_time:5.1f}s{best_marker}")

    total_time = time.time() - total_start

    # Sonuçları yazdır
    print(f"\n  {'=' * 66}")
    print(f"  EĞİTİM TAMAMLANDI!")
    print(f"  {'=' * 66}")
    print(f"  Toplam süre: {total_time:.1f} saniye ({total_time/60:.1f} dakika)")
    print(f"  En iyi model: Epoch {best_epoch}")
    print(f"  En iyi doğrulama hatası: {best_val_error:.2f}°")
    print(f"  Model kaydedildi: {BEST_MODEL_PATH}")

    # Eğitim grafiğini kaydet
    try:
        save_training_plot(train_losses, val_losses, train_errors, val_errors)
    except Exception as e:
        print(f"  Grafik kaydedilemedi: {e}")

    return model, best_val_error


def save_training_plot(train_losses, val_losses, train_errors, val_errors):
    """Eğitim sürecini grafik olarak kaydeder."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    epochs = range(1, len(train_losses) + 1)

    # Loss grafiği
    ax1.plot(epochs, train_losses, 'b-', label='Eğitim Loss', linewidth=2)
    ax1.plot(epochs, val_losses, 'r-', label='Doğrulama Loss', linewidth=2)
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('MSE Loss')
    ax1.set_title('Eğitim ve Doğrulama Loss')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Angular Error grafiği
    ax2.plot(epochs, train_errors, 'b-', label='Eğitim Hatası', linewidth=2)
    ax2.plot(epochs, val_errors, 'r-', label='Doğrulama Hatası', linewidth=2)
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Açısal Hata (°)')
    ax2.set_title('Eğitim ve Doğrulama Açısal Hata')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()

    plot_path = os.path.join(MODEL_SAVE_DIR, "training_plot.png")
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Eğitim grafiği kaydedildi: {plot_path}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description='GazeNet Model Eğitimi')
    parser.add_argument('--improved', action='store_true',
                        help='GazeNetImproved modelini kullan')
    parser.add_argument('--participants', type=int, default=None,
                        help='Kullanılacak katılımcı sayısı (varsayılan: hepsi)')
    parser.add_argument('--max-samples', type=int, default=None,
                        help='Kişi başı maksimum örnek sayısı')
    parser.add_argument('--epochs', type=int, default=None,
                        help='Epoch sayısı')
    parser.add_argument('--batch-size', type=int, default=None,
                        help='Batch boyutu')
    parser.add_argument('--lr', type=float, default=None,
                        help='Learning rate')

    args = parser.parse_args()

    # Ayarları güncelle
    if args.epochs:
        import config
        config.NUM_EPOCHS = args.epochs
        # Re-import
        from config import NUM_EPOCHS
    if args.batch_size:
        BATCH_SIZE = args.batch_size
    if args.lr:
        LEARNING_RATE = args.lr

    # Katılımcıları belirle
    pids = None
    if args.participants:
        pids = PARTICIPANT_IDS[:args.participants]
        print(f"\nSeçilen katılımcılar: {pids}")

    # Eğitimi başlat
    model, best_error = train_model(
        use_improved=args.improved,
        participant_ids=pids,
        max_samples=args.max_samples
    )
