"""
MODULE: app.py - THÀNH VIÊN 3 (UI & INTEGRATION)
Chức năng: Giao diện Streamlit - AI Vietnam Travel Guide
- Tab 1: Chat du lịch cá nhân hóa theo Profile khách hàng
- Tab 2: Dashboard & Bản đồ tương tác địa điểm bằng Folium
"""

import streamlit as st
import folium
from streamlit_folium import st_folium
import os
import json

# Import các module xử lý từ các thành viên khác
from data_processor import VietnamTravelProcessor
from llm_handler import TravelLLMHandler

# --- CẤU HÌNH TRANG WEB (PHẢI ĐẶT TRƯỚC MỌI st. KHÁC) ---
st.set_page_config(
    page_title="Vietnam AI Travel Guide",
    page_icon="🇻🇳",
    layout="wide"
)

# --- CACHE CÁC TÀI NGUYÊN NẶNG (Chỉ khởi tạo 1 lần duy nhất) ---
@st.cache_resource(show_spinner="🔄 Loading AI models (first time only)...")
def get_processor():
    return VietnamTravelProcessor()

@st.cache_resource(show_spinner="🔄 Connecting to Gemini AI...")
def get_handler():
    return TravelLLMHandler()

# --- TỰ ĐỘNG KHỞI TẠO VECTOR DATABASE NẾU CHƯA CÓ ---
db_dir = "./chroma_travel_db"
if not os.path.exists(db_dir) or not os.listdir(db_dir):
    with st.spinner("🗄️ Initializing travel database for the first time..."):
        try:
            p = get_processor()
            docs = p.load_and_preprocess(lang="en")
            p.create_vector_db(docs)
            st.success("✅ Database initialized successfully!")
        except Exception as e:
            st.warning(f"⚠️ Vector database auto-init failed: {e}")

# --- THIẾT KẾ GIAO DIỆN PREMIUM (CUSTOM CSS) ---
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Playfair+Display:wght@700;800&family=Lato:wght@300;400;600;700&display=swap');
    
    html, body, [class*="css"] { 
        font-family: 'Lato', sans-serif; 
    }
    
    .main-title { 
        font-family: 'Playfair Display', serif; 
        font-size: 2.8rem; 
        background: linear-gradient(135deg, #7B3F00, #C0392B, #E74C3C); 
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 800;
        margin-bottom: 0.2rem;
        line-height: 1.2;
    }
    
    .sub-title {
        font-size: 1.05rem;
        color: #777;
        margin-bottom: 1.5rem;
        font-weight: 300;
    }
    
    .dest-card { 
        background: #FFF8F0; 
        border-left: 4px solid #E8A020; 
        border-radius: 8px; 
        padding: 1rem; 
        margin: 0.5rem 0; 
    }
    
    .stat-box {
        background: linear-gradient(135deg, #7B3F00, #C0392B); 
        color: white; 
        border-radius: 12px; 
        padding: 1.2rem; 
        text-align: center; 
        box-shadow: 0 4px 15px rgba(192,57,43,0.3);
        transition: transform 0.2s ease;
    }
    
    .stat-box:hover {
        transform: translateY(-3px);
    }
    
    .stat-number {
        font-size: 2rem;
        font-weight: bold;
    }

    .chat-header {
        background: linear-gradient(135deg, rgba(123,63,0,0.08), rgba(192,57,43,0.08));
        border-radius: 12px;
        padding: 1rem 1.5rem;
        margin-bottom: 1rem;
        border: 1px solid rgba(192,57,43,0.15);
    }
</style>
""", unsafe_allow_html=True)

# --- SIDEBAR: CẤU HÌNH USER PROFILE ---
with st.sidebar:
    st.markdown("## 🗺️ Your Travel Profile")
    st.write("Customize your journey preferences:")
    
    budget = st.selectbox(
        "💰 Budget Level", 
        ["Budget (<$30/day)", "Mid-range ($30-80)", "Luxury (>$80/day)"]
    )
    
    pref = st.selectbox(
        "🎯 Travel Style", 
        ["Cultural & Spiritual", "Street Food & Culinary", "History & Heritage", "Adventure & Nature"]
    )
    
    days = st.slider("📅 Trip Duration (days)", 1, 14, 3)
    
    city = st.selectbox(
        "📍 Primary Destination", 
        ["Ha Noi", "Ho Chi Minh City", "Hue", "Hoi An", "Da Nang", "Ha Long Bay", "Nha Trang"]
    )
    
    lang = st.radio("🌐 Response Language", ["English", "Tiếng Việt"])
    
    st.markdown("---")
    
    if st.button("🚀 Re-index AI Database", use_container_width=True):
        with st.spinner("Processing travel database..."):
            try:
                p = get_processor()
                docs = p.load_and_preprocess(lang="en" if lang == "English" else "vi")
                if hasattr(p, 'create_vector_db'):
                    p.create_vector_db(docs)
                st.success(f"✅ Indexed {len(docs)} Vietnam destinations!")
            except Exception as e:
                st.error(f"❌ Initialization error: {e}")
    
    st.markdown("---")
    st.markdown("""
    **💡 Cách hỏi / How to ask:**
    - *"Tôi muốn đi chùa Hà Nội"*
    - *"Best pho restaurants in Hanoi?"*
    - *"Lên lịch 3 ngày ở Hội An"*
    - *"Plan 5-day trip Hoi An budget"*
    """)

# --- THIẾT KẾ TIÊU ĐỀ CHÍNH ---
st.markdown('<div class="main-title">🇻🇳 Vietnam AI Travel Guide</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-title">Trợ lý du lịch cá nhân hóa · Powered by RAG & Google Gemini AI</div>', unsafe_allow_html=True)

# --- TẠO CÁC TAB CHỨC NĂNG CHÍNH ---
tab_chat, tab_map = st.tabs(["💬 AI Travel Chat", "📍 Destination Map"])

# Gói gọn dữ liệu hồ sơ người dùng để gửi qua LLM
user_profile = {
    "budget": budget, 
    "preference": pref, 
    "days": days, 
    "language": lang
}

# --- TAB 1: GIAO DIỆN CHAT TƯƠNG TÁC RAG ---
with tab_chat:
    
    # Header thông tin ngôn ngữ
    lang_display = "🇬🇧 English" if lang == "English" else "🇻🇳 Tiếng Việt"
    st.markdown(f"""
    <div class="chat-header">
        <b>🤖 AI Guide</b> &nbsp;|&nbsp; {lang_display} &nbsp;|&nbsp; 
        📅 {days} ngày &nbsp;|&nbsp; 💰 {budget} &nbsp;|&nbsp; 📍 {city}
    </div>
    """, unsafe_allow_html=True)

    # Khởi tạo lịch sử cuộc trò chuyện trong Session State nếu chưa có
    if "messages" not in st.session_state:
        welcome = (
            "Xin chào! Tôi là trợ lý du lịch Việt Nam AI của bạn. Bạn muốn khám phá điều gì? "
            "Hỏi tôi về chùa chiền, ẩm thực, lịch trình, hoặc văn hóa Việt Nam nhé! 🙏"
            if lang == "Tiếng Việt"
            else "Hello! I'm your Vietnam AI Travel Guide. Ask me about temples, cuisine, trip itineraries, or Vietnamese culture! 🙏"
        )
        st.session_state.messages = [
            {"role": "assistant", "content": welcome}
        ]
    
    # Hiển thị lại toàn bộ các tin nhắn cũ trong lịch sử hội thoại
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            
    # Tiếp nhận phản hồi từ du khách
    placeholder = (
        "Hỏi tôi về du lịch Việt Nam... (vd: 'Chùa nào đẹp ở Hà Nội?')" 
        if lang == "Tiếng Việt" 
        else "Ask about Vietnam travel... (e.g. 'Ancient temples with lake views')"
    )
    
    if prompt := st.chat_input(placeholder):
        
        # Hiển thị tin nhắn người dùng ngay lập tức
        with st.chat_message("user"):
            st.markdown(prompt)
        st.session_state.messages.append({"role": "user", "content": prompt})
        
        # Gọi luồng xử lý RAG kết hợp với Mô hình ngôn ngữ lớn (Gemini)
        with st.chat_message("assistant"):
            with st.spinner("🔍 Đang tìm kiếm & soạn câu trả lời..." if lang == "Tiếng Việt" else "🔍 Searching database & crafting your answer..."):
                try:
                    # Lấy các module đã được cache
                    processor = get_processor()
                    handler = get_handler()
                    
                    # Bước 1: Phân loại câu hỏi (Guardrail)
                    classification = handler.classify_query(prompt)
                    
                    if classification["type"] == "out_of_scope":
                        answer = (
                            "Xin lỗi, tôi chỉ có thể hỗ trợ về du lịch, văn hóa và ẩm thực Việt Nam. "
                            "Bạn hãy hỏi tôi về các điểm đến, lịch trình hoặc món ăn Việt Nam nhé! 🇻🇳"
                            if lang == "Tiếng Việt"
                            else "I'm sorry, I can only assist with Vietnam travel, culture, and cuisine. Please ask about Vietnamese destinations, itineraries, or food! 🇻🇳"
                        )
                    else:
                        # Bước 2: Tìm kiếm tương đồng ngữ nghĩa qua ChromaDB
                        docs = processor.search_similar_places(prompt, k=3)
                        
                        # Bước 3: Gửi context + profile lên Gemini API
                        answer = handler.ask_ai(prompt, docs, user_profile, st.session_state.messages)
                    
                    st.markdown(answer)
                    st.session_state.messages.append({"role": "assistant", "content": answer})
                    
                except Exception as e:
                    err_msg = f"⚠️ Lỗi xử lý: {str(e)}" if lang == "Tiếng Việt" else f"⚠️ Processing error: {str(e)}"
                    st.error(err_msg)
                    st.session_state.messages.append({"role": "assistant", "content": err_msg})
    
    # Nút xóa lịch sử chat
    if len(st.session_state.get("messages", [])) > 1:
        if st.button("🗑️ Clear Chat History", key="clear_chat"):
            st.session_state.messages = []
            st.rerun()

# --- TAB 2: ĐỒ THỊ VÀ BẢN ĐỒ TƯƠNG TÁC FOLIUM ---
with tab_map:
    st.markdown("### 🗺️ Vietnam Destinations Map")
    st.write("Explore top spiritual, culinary, and cultural venues from our database.")
    
    # Thiết lập tọa độ trung tâm mặc định cho bản đồ Việt Nam
    map_center = [16.0, 108.0]
    m = folium.Map(location=map_center, zoom_start=6, control_scale=True)
    
    # Đọc dữ liệu địa điểm thực tế từ places_vietnam.json
    map_places = []
    try:
        with open("places_vietnam.json", encoding="utf-8") as f:
            places_data = json.load(f)
        for p in places_data:
            ptypes = [t.lower() for t in p.get("type", [])]
            if any(t in ptypes for t in ["tam_linh", "spiritual", "pagoda", "temple"]):
                mapped_type = "Spiritual"
            elif any(t in ptypes for t in ["culinary", "food", "market"]):
                mapped_type = "Culinary"
            elif any(t in "".join(p.get("tags", [])).lower() for t in ["food", "culinary", "eat", "restaurant", "market"]):
                mapped_type = "Culinary"
            else:
                mapped_type = "Culture"
            map_places.append({
                "name": p.get("name_en", p.get("name_vi", "Unknown Place")),
                "city": p.get("city", "Unknown City"),
                "lat": p["coords"]["lat"],
                "lng": p["coords"]["lng"],
                "type": mapped_type
            })
    except Exception as e:
        st.warning(f"⚠️ Could not load map data: {e}")
        map_places = [
            {"name": "Tran Quoc Pagoda", "city": "Ha Noi", "lat": 21.0469, "lng": 105.8364, "type": "Spiritual"},
            {"name": "Thien Mu Pagoda", "city": "Hue", "lat": 16.4532, "lng": 107.5417, "type": "Spiritual"},
            {"name": "Hoi An Old Town", "city": "Hoi An", "lat": 15.8801, "lng": 108.3380, "type": "Culture"},
            {"name": "Ben Thanh Market", "city": "Ho Chi Minh City", "lat": 10.7719, "lng": 106.6983, "type": "Culinary"}
        ]
    
    # Vẽ các điểm đánh dấu lên bản đồ
    color_map = {"Spiritual": "red", "Culinary": "blue", "Culture": "orange"}
    icon_map = {"Spiritual": "star", "Culinary": "cutlery", "Culture": "home"}
    
    for place in map_places:
        ptype = place["type"]
        color = color_map.get(ptype, "gray")
        folium.Marker(
            location=[place["lat"], place["lng"]],
            popup=folium.Popup(
                f"<b>{place['name']}</b><br>📍 {place['city']}<br>🏷️ {ptype}",
                max_width=200
            ),
            tooltip=f"📌 {place['name']}",
            icon=folium.Icon(color=color, icon="info-sign")
        ).add_to(m)
        
    # Hiển thị bản đồ
    st_folium(m, width="100%", height=550, returned_objects=[])
    
    # Legend
    st.markdown("""
    <div style="display:flex; gap:1.5rem; margin: 0.5rem 0 1.5rem 0; font-size:0.9rem;">
        <span>🔴 Spiritual / Temple</span>
        <span>🔵 Culinary / Food</span>
        <span>🟠 Culture / Heritage</span>
    </div>
    """, unsafe_allow_html=True)
    
    # Dashboard thống kê
    st.markdown("---")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown(f'<div class="stat-box"><div class="stat-number">{len(map_places)}</div>Total Venues</div>', unsafe_allow_html=True)
    with col2:
        cities_count = len(set(p["city"] for p in map_places)) if map_places else 0
        st.markdown(f'<div class="stat-box"><div class="stat-number">{cities_count}</div>Cities Covered</div>', unsafe_allow_html=True)
    with col3:
        spiritual_count = sum(1 for p in map_places if p["type"] == "Spiritual")
        st.markdown(f'<div class="stat-box"><div class="stat-number">{spiritual_count}</div>Sacred Sites</div>', unsafe_allow_html=True)