import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.preprocessing import StandardScaler
import numpy as np

# 1. Генерация синтетических данных
# Признаки: [температура, давление, влажность, скорость_ветра, осадки]
np.random.seed(42)
n_samples = 1000

# Генерация признаков
temperature = np.random.uniform(10, 35, n_samples)  # температура от 10 до 35
pressure = np.random.uniform(730, 770, n_samples)   # давление
humidity = np.random.uniform(30, 100, n_samples)    # влажность 30-100%
wind_speed = np.random.uniform(0, 15, n_samples)    # скорость ветра
precipitation = np.random.uniform(0, 10, n_samples) # осадки в мм

# Создаем целевой признак (идти на рыбалку = 1)
# Простые правила для генерации меток:
# 1. Температура 15-28 градусов
# 2. Влажность < 80%
# 3. Скорость ветра < 10 м/с
# 4. Осадки < 2 мм
y = ((temperature >= 15) & (temperature <= 28) & 
     (humidity < 80) & (wind_speed < 10) & 
     (precipitation < 2)).astype(int)

X = np.column_stack([temperature, pressure, humidity, wind_speed, precipitation])

# 2. Нормализация данных
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 3. Разделение на тренировочную и тестовую выборки
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

# 4. Преобразование в тензоры PyTorch
X_train_tensor = torch.FloatTensor(X_train)
y_train_tensor = torch.FloatTensor(y_train).unsqueeze(1)
X_test_tensor = torch.FloatTensor(X_test)
y_test_tensor = torch.FloatTensor(y_test).unsqueeze(1)

# 5. Определение архитектуры нейросети
class FishingNet(nn.Module):
    def __init__(self, input_size):
        super(FishingNet, self).__init__()
        self.layer1 = nn.Linear(input_size, 10)
        self.layer2 = nn.Linear(10, 5)
        self.layer3 = nn.Linear(5, 1)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.1)
        self.sigmoid = nn.Sigmoid()
        
    def forward(self, x):
        x = self.relu(self.layer1(x))
        x = self.dropout(x)
        x = self.relu(self.layer2(x))
        x = self.layer3(x)
        return self.sigmoid(x)

# 6. Инициализация модели
input_size = X_train.shape[1]
model = FishingNet(input_size)

# 7. Определение функции потерь и оптимизатора
criterion = nn.BCELoss()
optimizer = optim.Adam(model.parameters(), lr=0.01)

# 8. Обучение модели
epochs = 200
train_losses = []
test_losses = []

for epoch in range(epochs):
    # Обучение
    model.train()
    optimizer.zero_grad()
    
    outputs = model(X_train_tensor)
    loss = criterion(outputs, y_train_tensor)
    
    loss.backward()
    optimizer.step()
    
    # Валидация
    model.eval()
    with torch.no_grad():
        test_outputs = model(X_test_tensor)
        test_loss = criterion(test_outputs, y_test_tensor)
    
    train_losses.append(loss.item())
    test_losses.append(test_loss.item())
    
    if (epoch + 1) % 50 == 0:
        print(f'Epoch [{epoch+1}/{epochs}], Train Loss: {loss.item():.4f}, Test Loss: {test_loss.item():.4f}')

# 9. Оценка модели
model.eval()
with torch.no_grad():
    predictions = model(X_test_tensor)
    predicted_classes = (predictions > 0.5).float()
    accuracy = (predicted_classes.eq(y_test_tensor).sum() / float(y_test_tensor.shape[0])).item()
    print(f'\nТочность модели на тестовых данных: {accuracy*100:.2f}%')

# 10. Функция для предсказания
def should_i_go_fishing(temperature, pressure, humidity, wind_speed, precipitation):
    """
    Предсказывает, идти ли на рыбалку
    
    Параметры:
    temperature - температура в °C
    pressure - атмосферное давление в мм рт. ст.
    humidity - влажность в %
    wind_speed - скорость ветра в м/с
    precipitation - осадки в мм
    """
    # Создаем вектор признаков
    features = np.array([[temperature, pressure, humidity, wind_speed, precipitation]])
    
    # Нормализуем
    features_scaled = scaler.transform(features)
    
    # Преобразуем в тензор
    features_tensor = torch.FloatTensor(features_scaled)
    
    # Предсказание
    model.eval()
    with torch.no_grad():
        prediction = model(features_tensor)
        probability = prediction.item()
        decision = prediction > 0.5
    
    return {
        'probability': probability,
        'decision': 'ИДТИ на рыбалку' if decision else 'НЕ идти на рыбалку',
        'confidence': f'{probability*100:.1f}%'
    }

# 11. Примеры использования
print("\n" + "="*50)
print("Примеры предсказаний:")
print("="*50)

# Идеальные условия
print("\n1. Идеальные условия:")
result = should_i_go_fishing(22, 750, 65, 3, 0)
print(f"   Температура: 22°C, Влажность: 65%, Ветер: 3 м/с")
print(f"   Решение: {result['decision']} (уверенность: {result['confidence']})")

# Плохие условия
print("\n2. Плохие условия:")
result = should_i_go_fishing(10, 730, 90, 12, 5)
print(f"   Температура: 10°C, Влажность: 90%, Ветер: 12 м/с, Дождь: 5 мм")
print(f"   Решение: {result['decision']} (уверенность: {result['confidence']})")

# Граничные условия
print("\n3. Граничные условия:")
result = should_i_go_fishing(15, 740, 79, 9, 1)
print(f"   Температура: 15°C, Влажность: 79%, Ветер: 9 м/с, Дождь: 1 мм")
print(f"   Решение: {result['decision']} (уверенность: {result['confidence']})")

# 12. Сохранение модели (опционально)
torch.save({
    'model_state_dict': model.state_dict(),
    'scaler': scaler,
    'input_size': input_size
}, 'fishing_model.pth')

print("\n" + "="*50)
print("Модель сохранена как 'fishing_model.pth'")
print("="*50)

# 13. Загрузка модели (пример)
def load_fishing_model(model_path='fishing_model.pth'):
    checkpoint = torch.load(model_path)
    model = FishingNet(checkpoint['input_size'])
    model.load_state_dict(checkpoint['model_state_dict'])
    scaler = checkpoint['scaler']
    return model, scaler
