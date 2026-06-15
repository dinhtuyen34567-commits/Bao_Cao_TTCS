"""
MODULE: llm_handler.py - THÀNH VIÊN 2 (AI ENGINEER)
Chức năng:
- Kết nối bảo mật tới Google Gemini API bằng Google GenAI SDK
- Xây dựng Query Classifier tự động phân tách ý định du khách (Guardrail)
- Thiết kế Hệ thống System Prompt đa ngôn ngữ thông minh
- Điều phối Personalization Engine tích hợp bộ nhớ lịch sử hội thoại
"""

import os
import google.generativeai as genai
from dotenv import load_dotenv

# Tự động nạp cấu hình khóa bảo mật từ tệp .env
load_dotenv()

class TravelLLMHandler:
    # Tập hợp các từ khóa lõi phục vụ thuật toán phân loại nhanh các truy vấn du lịch Việt Nam
    TRAVEL_KEYWORDS = [
        "temple", "pagoda", "museum", "food", "restaurant", "pho", "banh mi", 
        "festival", "vietnam", "hanoi", "hue", "hoi an", "culture", "spiritual", 
        "history", "travel", "trip", "visit", "chua", "den", "am thuc", "du lich", 
        "hanh trinh", "tham quan", "lo trinh", "dac san", "mon an"
    ]

    def __init__(self):
        # Đọc khóa API an toàn từ môi trường hệ thống
        api_key = os.getenv("GEMINI_API_KEY")
        self.model = None
        
        if api_key and api_key != "your_key_here":
            genai.configure(api_key=api_key)
            # Khởi tạo phiên bản mô hình tối ưu về chi phí và tốc độ của Google
            self.model = genai.GenerativeModel("gemini-2.5-flash")

    def classify_query(self, query):
        """
        Query Classifier: Phân loại câu hỏi thành các nhóm nghiệp vụ du lịch. 
        Đóng vai trò Guardrail chặn các câu hỏi độc hại hoặc lạc đề.
        """
        q = query.strip().lower()
        
        # 1. Kiểm tra nhanh lời chào hoặc hội thoại cơ bản (Không chặn)
        greetings = [
            "hello", "hi", "hey", "chao", "xin chao", "chào", "xin chào", "tạm biệt", "bye", 
            "goodbye", "bạn là ai", "who are you", "ok", "cảm ơn", "cám ơn", "thanks", "thank you",
            "tư vấn", "help", "giúp", "alo", "helo", "gì thế", "sức khỏe"
        ]
        if any(g in q for g in greetings):
            return {"type": "trip_plan", "label": "General Chat"}  # Cho phép đi tiếp
            
        # 2. Khớp từ khóa du lịch (Có dấu và không dấu tiếng Việt)
        score = sum(1 for kw in self.TRAVEL_KEYWORDS if kw in q)
        
        place_kw = [
            "where", "find", "locate", "near", "best", "recommend", "o dau", "tim", "ở đâu", 
            "chỗ nào", "địa chỉ", "địa điểm", "nhà hàng", "quán ăn", "đi đâu", "tham quan", "ghé"
        ]
        culture_kw = [
            "mean", "significance", "why", "history", "tradition", "custom", "ritual", "tai sao", 
            "y nghia", "tại sao", "ý nghĩa", "sự tích", "lịch sử", "truyền thuyết", "phong tục", "văn hóa"
        ]
        plan_kw = [
            "plan", "itinerary", "days", "budget", "schedule", "trip", "journey", "lich trinh", 
            "ngay", "tien", "lộ trình", "lịch trình", "kế hoạch", "ngày", "chi phí", "ngân sách", "tiền"
        ]
        
        ps = sum(1 for k in place_kw if k in q)
        cs = sum(1 for k in culture_kw if k in q)
        pls = sum(1 for k in plan_kw if k in q)
        
        # 3. Nếu nghi ngờ là Out of Scope -> Dùng LLM kiểm tra lại để tránh "đần"
        if score == 0 and ps == 0 and cs == 0 and pls == 0:
            if self.model:
                try:
                    # Kiểm tra nhanh bằng Gemini
                    check_prompt = f"""You are a query classifier for a Vietnam travel assistant. 
Determine if the query is RELATED to Vietnam travel, culture, cuisine, history, or basic conversation/greetings.
Respond with ONLY "yes" (if it is related) or "no" (if it is completely out of scope, e.g. coding help, math, stock market, other countries).

Query: "{query}"
Response:"""
                    response = self.model.generate_content(check_prompt)
                    res = response.text.strip().lower()
                    if "yes" in res:
                        # Trả về nhãn hợp lệ để đi tiếp
                        return {"type": "culture_explain", "label": "Culture & History"}
                except Exception:
                    pass
            
            return {"type": "out_of_scope", "label": "Out of scope"}
            
        scores = {
            "place_search": ps + score * 0.3,
            "culture_explain": cs + score * 0.3,
            "trip_plan": pls + score * 0.3
        }
        
        best_intent = max(scores, key=scores.get)
        labels = {
            "place_search": "Place Search", 
            "culture_explain": "Culture & History", 
            "trip_plan": "Trip Planning"
        }
        return {"type": best_intent, "label": labels[best_intent]}

    def build_system_prompt(self, context, user_profile):
        """
        System Prompt Engineering: Thiết kế cấu trúc chỉ thị nghiêm ngặt cho Gemini,
        ép mô hình bám sát dữ liệu RAG thu hồi, loại bỏ hoàn toàn hiện tượng Hallucination.
        """
        budget = user_profile.get("budget", "flexible")
        pref = user_profile.get("preference", "Cultural & Spiritual")
        lang = user_profile.get("language", "English")
        days = user_profile.get("days", 3)
        
        return f"""You are a knowledgeable, elite AI Travel Guide specializing in Vietnam's cultural, spiritual, and culinary experiences for international tourists.

== RETRIEVED LOCAL DESTINATION DATA ==
{context}
======================================

USER PERSONALIZATION PROFILE:
- Current Target Budget: {budget}
- Core Travel Preference Style: {pref}
- Planned Duration: {days} days
- Communication Language: {lang}

MANDATORY RESPONSE RULES:
1. TRUTHFULNESS: ONLY use the destination data provided above. Never hallucinate or fabricate place details, coords, or tips.
2. LANGUAGE: You MUST respond entirely in {lang}.
3. PERSONALIZATION: If preference is spiritual/cultural, emphasize mindfulness, architecture, and ritual significance. If culinary, focus heavily on flavor profiles, ingredients, and local dining secrets. Keep the budget constraint in mind.
4. CULTURAL STORYTELLING: Do NOT just list dry facts. ALWAYS weave a rich, emotional cultural story about the venues. Make the tourist truly feel the soul and heritage of Vietnam.
5. FORMATTING: Use rich Markdown formatting with relevant emojis and bullet points to ensure high readability. End your response with 1-2 personalized follow-up suggestions.
6. GUARDRAIL: If the user query is unrelated to Vietnam travel, politely decline and steer them back to exploring Vietnam's heritage.
7. MISSED CONTEXT: If the retrieved database context doesn't contain adequate info for the question, say: "I couldn't find specific details in my localized database. Could you please rephrase or mention a different Vietnamese destination?"
"""

    def ask_ai(self, query, docs, user_profile=None, chat_history=None):
        """Điều phối trung tâm gửi gói tin Prompt lên Google Gemini API và nhận phản hồi."""
        if user_profile is None:
            user_profile = {}
            
        # Trích xuất gộp toàn bộ nội dung văn bản từ các văn bản RAG tìm được
        context = "\n---\n".join([d.page_content for d in docs]) if docs else "No specific destination data found."
        
        # Xây dựng Prompts hệ thống cá nhân hóa
        prompt = self.build_system_prompt(context, user_profile)
        
        # Tích hợp bộ nhớ ngữ cảnh ngắn hạn (Lấy tối đa 4 lượt thoại gần nhất để tránh tràn ngữ cảnh)
        if chat_history:
            recent_history = chat_history[-4:]
            history_text = "\n".join([
                f"{'Tourist' if m['role']=='user' else 'Guide'}: {m['content'][:200]}" 
                for m in recent_history
            ])
            prompt += f"\n\n--- RECENT CONVERSATION CONTEXT ---\n{history_text}\n"
            
        # Đính kèm câu hỏi hiện tại của du khách
        prompt += f"\nTourist Current Query: {query}\nGuide Response:"
        
        if self.model:
            try:
                # Gửi cấu trúc chuỗi sang API của Google Gemini
                response = self.model.generate_content(
                    contents=[{"role": "user", "parts": [prompt]}]
                )
                return response.text
            except Exception as e:
                return f"⚠️ Google Gemini API Error: {str(e)}"
                
        return "⚠️ Configuration Error: Please set a valid GEMINI_API_KEY in your .env file."