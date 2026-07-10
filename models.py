def get_custom_css():
    return """
    <style>
    /* Import modern typography */
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700&display=swap');
    /* Global typography overrides */
    html, body, [class*="css"], .stMarkdown {
        font-family: 'Outfit', sans-serif !important;
    }
    /* Gradient Title */
    .title-text {
        background: linear-gradient(135deg, #FF6B6B 0%, #A855F7 50%, #4F46E5 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 3rem;
        font-weight: 700;
        text-align: center;
        margin-bottom: 0.5rem;
        animation: fadeIn 1.2s ease-out;
    }
    
    .subtitle-text {
        text-align: center;
        color: #9CA3AF;
        font-size: 1.15rem;
        margin-bottom: 2rem;
        font-weight: 300;
    }
    /* Glassmorphism Cards */
    .glass-card {
        background: rgba(17, 24, 39, 0.55);
        backdrop-filter: blur(16px);
        -webkit-backdrop-filter: blur(16px);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 16px;
        padding: 24px;
        margin-bottom: 20px;
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.37);
        transition: transform 0.3s cubic-bezier(0.175, 0.885, 0.32, 1.275), border-color 0.3s ease;
    }
    
    .glass-card:hover {
        transform: translateY(-4px);
        border-color: rgba(168, 85, 247, 0.4);
    }
    /* Interactive badges for emotions */
    .emotion-badge {
        display: inline-flex;
        align-items: center;
        padding: 6px 14px;
        border-radius: 9999px;
        font-size: 0.85rem;
        font-weight: 600;
        margin-right: 8px;
        margin-bottom: 8px;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.1);
        animation: pulse 2s infinite;
    }
    .badge-bored {
        background: linear-gradient(135deg, #475569 0%, #64748B 100%);
        color: #F8FAFC;
    }
    
    .badge-confident {
        background: linear-gradient(135deg, #059669 0%, #10B981 100%);
        color: #ECFDF5;
    }
    
    .badge-confused {
        background: linear-gradient(135deg, #D97706 0%, #F59E0B 100%);
        color: #FFFBEB;
    }
    
    .badge-curious {
        background: linear-gradient(135deg, #7C3AED 0%, #8B5CF6 100%);
        color: #F5F3FF;
    }
    
    .badge-frustrated {
        background: linear-gradient(135deg, #DC2626 0%, #EF4444 100%);
        color: #FEF2F2;
    }
    /* Keyframes for animations */
    @keyframes fadeIn {
        from { opacity: 0; transform: translateY(15px); }
        to { opacity: 1; transform: translateY(0); }
    }
    
    @keyframes pulse {
        0% { transform: scale(1); }
        50% { transform: scale(1.03); }
        100% { transform: scale(1); }
    }
    
    @keyframes slideInLeft {
        from { opacity: 0; transform: translateX(-20px); }
        to { opacity: 1; transform: translateX(0); }
    }
    /* Custom response block styling */
    .response-container {
        border-left: 4px solid #A855F7;
        background: rgba(168, 85, 247, 0.05);
        padding: 16px 20px;
        border-radius: 0 12px 12px 0;
        margin-top: 15px;
        animation: slideInLeft 0.5s ease-out;
    }
    /* Custom progress bar styles to override default Streamlit bars */
    div[data-testid="stMarkdownContainer"] p {
        margin-bottom: 4px;
    }
    /* Sidebar tweaks */
    .css-1cd4c41 {
        background-color: #0b0f19 !important;
    }
    
    /* Styled lists for guidelines */
    .premium-list {
        list-style: none;
        padding-left: 0;
    }
    
    .premium-list li {
        position: relative;
        padding-left: 24px;
        margin-bottom: 12px;
        font-size: 0.95rem;
    }
    
    .premium-list li::before {
        content: "✦";
        position: absolute;
        left: 0;
        color: #8B5CF6;
        font-weight: bold;
    }
    
    /* Stats grid */
    .stats-grid {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
        gap: 16px;
        margin-bottom: 24px;
    }
    
    .stat-card {
        background: rgba(255, 255, 255, 0.02);
        border: 1px solid rgba(255, 255, 255, 0.05);
        border-radius: 12px;
        padding: 16px;
        text-align: center;
    }
    
    .stat-val {
        font-size: 1.8rem;
        font-weight: 700;
        color: #A855F7;
        margin-bottom: 4px;
    }
    
    .stat-label {
        font-size: 0.8rem;
        color: #9CA3AF;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    
    /* Comparison Container */
    .compare-container {
        display: grid;
        grid-template-columns: 1fr 1fr;
        gap: 20px;
    }
    @media (max-width: 768px) {
        .compare-container {
            grid-template-columns: 1fr;
        }
    }
    </style>
    """
def get_emotion_badge(emotion):
    badge_class = f"badge-{emotion.lower()}"
    return f'<span class="emotion-badge {badge_class}">{emotion}</span>'
def render_glass_card(title, content_html, icon=""):
    title_html = f"<h3>{icon} {title}</h3>" if title else ""
    return f"""
    <div class="glass-card">
        {title_html}
        {content_html}
    </div>
    """
def render_stat_card(value, label):
    return f"""
    <div class="stat-card">
        <div class="stat-val">{value}</div>
        <div class="stat-label">{label}</div>
    </div>
    """
