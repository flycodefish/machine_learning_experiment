
from flask import Flask, request, jsonify
import joblib
import numpy as np
import json
import re
import jieba
from flask_cors import CORS

app = Flask(__name__)
CORS(app)  # 允许跨域请求

# 加载模型和组件
print("正在加载模型和组件...")
try:
    tfidf_vectorizer = joblib.load("tfidf_vectorizer.pkl")
    feature_selector = joblib.load("feature_selector.pkl")
    best_model = joblib.load("final_best_model.pkl")
    
    # 尝试加载标准化器
    try:
        scaler = joblib.load("scaler.pkl")
    except:
        scaler = None
    
    # 加载类别映射
    with open("label_to_category.json", "r", encoding="utf-8") as f:
        label_to_category = json.load(f)
    label_to_category = {int(k): v for k, v in label_to_category.items()}
    
    print("✅ 所有组件加载完成！")
    
except Exception as e:
    print(f"❌ 加载失败: {e}")
    raise e

# 文本预处理函数
def basic_text_cleaning(text):
    """基本文本清洗"""
    if not isinstance(text, str):
        return ""
    
    # 去除HTML标签
    text = re.sub(r"<[^>]+>", "", text)
    # 去除URL链接
    text = re.sub(r"http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\(\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+", "", text)
    # 去除邮箱
    text = re.sub(r"\S+@\S+", "", text)
    # 去除特殊字符
    text = re.sub(r"[^\w\u4e00-\u9fff\s]", "", text)
    # 合并空白字符
    text = re.sub(r"\s+", " ", text)
    
    return text.strip()

def chinese_segmentation(text, mode="precise"):
    """中文分词"""
    if not isinstance(text, str) or len(text.strip()) == 0:
        return ""
    
    if mode == "precise":
        words = jieba.cut(text, cut_all=False)
    elif mode == "search":
        words = jieba.cut_for_search(text)
    else:
        words = jieba.cut(text, cut_all=False)
    
    return " ".join(words)

# 停用词列表（简化版）
stopwords_cn = {"的", "了", "在", "是", "我", "有", "和", "就", "不", "人", "都", "一", "个", "上", "也", "很", "到"}

def preprocess_text(text, remove_stopwords=True):
    """完整文本预处理"""
    cleaned = basic_text_cleaning(text)
    segmented = chinese_segmentation(cleaned, mode="precise")
    
    if remove_stopwords:
        words = segmented.split()
        filtered_words = [word for word in words if word not in stopwords_cn and len(word) > 1]
        return " ".join(filtered_words)
    
    return segmented

def preprocess_pipeline(text, tfidf_vectorizer, feature_selector, scaler=None):
    """预处理管道"""
    processed_text = preprocess_text(text, remove_stopwords=True)
    tfidf_features = tfidf_vectorizer.transform([processed_text])
    selected_features = feature_selector.transform(tfidf_features)
    
    if scaler is not None:
        selected_features = scaler.transform(selected_features)
    
    return selected_features, processed_text

@app.route("/")
def home():
    return jsonify({
        "message": "新闻分类API服务",
        "status": "运行中",
        "endpoints": {
            "/predict": "POST - 预测新闻类别",
            "/health": "GET - 健康检查"
        }
    })

@app.route("/health")
def health():
    return jsonify({"status": "healthy"})

@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json()
        
        if not data or "text" not in data:
            return jsonify({"error": "请提供新闻文本"}), 400
        
        text = data["text"]
        
        # 预处理和预测
        features, processed_text = preprocess_pipeline(
            text, tfidf_vectorizer, feature_selector, scaler
        )
        
        # 预测
        if hasattr(best_model, "predict_proba"):
            probabilities = best_model.predict_proba(features)[0]
            prediction = best_model.predict(features)[0]
            confidence = float(probabilities[prediction])
            
            # 获取所有类别概率
            all_categories = []
            for i, prob in enumerate(probabilities):
                category = label_to_category.get(i, f"未知({i})")
                all_categories.append({
                    "category": category,
                    "label": i,
                    "probability": float(prob)
                })
            
            # 按概率排序
            all_categories.sort(key=lambda x: x["probability"], reverse=True)
            
            response = {
                "text": text[:200] + "..." if len(text) > 200 else text,
                "predicted_category": label_to_category.get(int(prediction), f"未知({prediction})"),
                "predicted_label": int(prediction),
                "confidence": confidence,
                "top_categories": all_categories[:5],  # 前5个类别
                "processed_text": processed_text[:200] + "..." if len(processed_text) > 200 else processed_text,
                "timestamp": datetime.datetime.now().isoformat()
            }
        else:
            prediction = best_model.predict(features)[0]
            response = {
                "text": text[:200] + "..." if len(text) > 200 else text,
                "predicted_category": label_to_category.get(int(prediction), f"未知({prediction})"),
                "predicted_label": int(prediction),
                "confidence": None,
                "processed_text": processed_text[:200] + "..." if len(processed_text) > 200 else processed_text,
                "timestamp": datetime.datetime.now().isoformat()
            }
        
        return jsonify(response)
        
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    import datetime
    print("新闻分类API服务启动中...")
    app.run(host="0.0.0.0", port=5000, debug=False)
