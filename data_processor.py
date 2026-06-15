"""
MODULE: data_processor.py - THÀNH VIÊN 1 (DATA ENGINEER)
Chức năng:
- Đọc dữ liệu địa điểm du lịch Việt Nam từ JSON
- ETL: chuyển đổi thông tin đa ngôn ngữ sang dạng Document có cấu trúc
- Nhúng vector bằng mô hình offline HuggingFace MiniLM
- Lưu trữ cục bộ và truy xuất từ ChromaDB
- Xây dựng công cụ đối sánh Semantic Search vs Keyword Matching
"""

import json
import re
import time
import os
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.documents import Document

# Global cache for embeddings to prevent reloading on every request/rerun
_embeddings_cache = None

class VietnamTravelProcessor:
    def __init__(self, json_path="places_vietnam.json", persist_directory="./chroma_travel_db"):
        global _embeddings_cache
        self.json_path = json_path
        self.persist_directory = persist_directory
        
        # Sử dụng mô hình nhúng offline miễn phí hỗ trợ đa ngôn ngữ
        if _embeddings_cache is None:
            _embeddings_cache = HuggingFaceEmbeddings(
                model_name="sentence-transformers/all-MiniLM-L6-v2"
            )
        self.embeddings = _embeddings_cache

    def load_and_preprocess(self, lang="en"):
        """
        ETL Pipeline: Làm sạch dữ liệu JSON và chuyển hóa thành danh sách 
        các Document cấu trúc tự nhiên chuẩn bị cho quá trình Vector Embeddings.
        """
        if not os.path.exists(self.json_path):
            raise FileNotFoundError(f"Không tìm thấy file dữ liệu: {self.json_path}")
            
        with open(self.json_path, encoding="utf-8") as f:
            places = json.load(f)
            
        documents = []
        for p in places:
            # Lựa chọn mô tả dựa theo ngôn ngữ hệ thống được thiết lập
            desc = p["description_en"] if lang == "en" else p["description_vi"]
            
            # Khởi tạo chuỗi văn bản ngữ nghĩa để nhúng vector
            content = (
                f"Place Name: {p['name_en']} ({p['name_vi']})\n"
                f"Location City: {p['city']}\n"
                f"Category Type: {', '.join(p['type'])}\n"
                f"Overview Description: {desc}\n"
                f"Cultural & Historical Story: {p['cultural_story']}\n"
                f"Best Time to Visit: {p['best_time']}\n"
                f"Dress Code & Etiquette: {p['dress_code']}\n"
                f"Local Tips for Visitors: {p['local_tips']}\n"
                f"Famous Nearby Culinary Food: {', '.join(p['nearby_food'])}\n"
                f"Estimated Budget Cost: {p['budget_vnd']:,} VND\n"
                f"Search Tags: {', '.join(p['tags'])}\n"
            )
            
            # Đóng gói dữ liệu kèm siêu dữ liệu (Metadata) hỗ trợ bộ UI vẽ bản đồ
            doc = Document(
                page_content=content,
                metadata={
                    "place_id": p["place_id"],
                    "name_en": p["name_en"],
                    "name_vi": p["name_vi"],
                    "city": p["city"],
                    "lat": p["coords"]["lat"],
                    "lng": p["coords"]["lng"],
                    "type": ",".join(p["type"])
                }
            )
            documents.append(doc)
        return documents

    def create_vector_db(self, documents):
        """Khởi tạo và ghi đè danh sách vector vào ChromaDB cục bộ."""
        db = Chroma.from_documents(
            documents=documents,
            embedding=self.embeddings,
            persist_directory=self.persist_directory
        )
        return db

    def search_similar_places(self, query, k=3):
        """RAG Semantic Search: Tìm kiếm tương đồng ngữ nghĩa dựa trên không gian vector."""
        db = Chroma(
            persist_directory=self.persist_directory, 
            embedding_function=self.embeddings
        )
        return db.similarity_search(query, k=k)

    def keyword_search(self, query, k=5):
        """Keyword Search truyền thống: Tìm kiếm so khớp từ khóa chính xác để đối sánh."""
        if not os.path.exists(self.json_path):
            return []
            
        with open(self.json_path, encoding="utf-8") as f:
            places = json.load(f)
            
        words = re.findall(r'\w+', query.lower())
        results = []
        
        for p in places:
            # Tạo tổ hợp văn bản thô để quét từ khóa
            searchable_text = " ".join([
                p["name_en"], p["name_vi"], p["description_en"], 
                p["cultural_story"], " ".join(p["tags"])
            ]).lower()
            
            # Tính toán điểm tần suất xuất hiện từ khóa trùng lặp
            score = sum(1 for w in words if w in searchable_text)
            if score > 0:
                results.append({**p, "score": score})
                
        # Sắp xếp giảm dần theo điểm từ khóa
        return sorted(results, key=lambda x: -x["score"])[:k]

    def compare_search(self, query, k=3):
        """Hàm thực nghiệm: Đo đạc tốc độ xử lý giữa RAG và Tìm kiếm truyền thống."""
        # Kiểm thử tốc độ RAG Vector Search
        t0 = time.time()
        rag_results = self.search_similar_places(query, k)
        rag_time = round((time.time() - t0) * 1000, 1)
        
        # Kiểm thử tốc độ Keyword Search
        t0 = time.time()
        kw_results = self.keyword_search(query, k)
        kw_time = round((time.time() - t0) * 1000, 1)
        
        return {
            "rag": rag_results,
            "rag_ms": rag_time,
            "kw": kw_results,
            "kw_ms": kw_time
        }