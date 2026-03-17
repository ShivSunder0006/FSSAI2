import streamlit as st
import tempfile
import os
from pathlib import Path
from PIL import Image
import base64

# Import the pipeline orchestrator
from pipeline.orchestrator import process_food_label_image
import config

# Setup page configuration
st.set_page_config(
    page_title="FSSAI Compliance Checker",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for a premium look
st.markdown("""
<style>
    /* Dark Theme Optimization */
    .stApp {
        background-color: #0E1117;
        color: #FAFAFA;
    }
    
    /* Elegant headers */
    h1, h2, h3 {
        color: #E0E0E0;
        font-family: 'Inter', sans-serif;
        font-weight: 600;
    }
    
    /* Result Badges */
    .badge-permitted {
        background-color: rgba(33, 150, 83, 0.2);
        color: #4CAF50;
        padding: 5px 12px;
        border-radius: 12px;
        font-weight: 600;
        border: 1px solid rgba(76, 175, 80, 0.5);
    }
    .badge-restricted {
        background-color: rgba(242, 153, 74, 0.2);
        color: #FF9800;
        padding: 5px 12px;
        border-radius: 12px;
        font-weight: 600;
        border: 1px solid rgba(255, 152, 0, 0.5);
    }
    .badge-prohibited {
        background-color: rgba(235, 87, 87, 0.2);
        color: #F44336;
        padding: 5px 12px;
        border-radius: 12px;
        font-weight: 600;
        border: 1px solid rgba(244, 67, 54, 0.5);
    }
    .badge-unknown {
        background-color: rgba(130, 130, 130, 0.2);
        color: #9E9E9E;
        padding: 5px 12px;
        border-radius: 12px;
        font-weight: 600;
        border: 1px solid rgba(158, 158, 158, 0.5);
    }
    
    /* Glassmorphism containers */
    .glass-container {
        background: rgba(30, 30, 35, 0.6);
        backdrop-filter: blur(10px);
        border: 1px solid rgba(255, 255, 255, 0.05);
        border-radius: 12px;
        padding: 20px;
        margin-bottom: 20px;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
    }
</style>
""", unsafe_allow_html=True)

# Helper for status badges
def get_status_element(status: str) -> str:
    status_lower = status.lower()
    if 'permit' in status_lower:
        return f'<span class="badge-permitted">✅ PERMITTED</span>'
    elif 'restrict' in status_lower:
        return f'<span class="badge-restricted">⚠️ RESTRICTED</span>'
    elif 'prohibit' in status_lower or 'ban' in status_lower:
        return f'<span class="badge-prohibited">❌ PROHIBITED</span>'
    else:
        return f'<span class="badge-unknown">❓ UNKNOWN</span>'

def main():
    # Sidebar
    with st.sidebar:
        st.write("## ⚙️ Settings & Status")
        
        # Check system readiness
        kb_exists = os.path.exists(config.VECTOR_STORE_DIR) and len(os.listdir(config.VECTOR_STORE_DIR)) > 0
        st.write("### System Status")
        if kb_exists:
            st.success("✅ Knowledge Base Ready")
        else:
            st.error("❌ Knowledge Base Missing\nRun `python knowledge_base/builder.py`")
            
        if config.GEMINI_API_KEY:
            st.success("✅ LLM Connected (Gemini)")
        else:
            st.error("❌ LLM API Key Missing")
            
        st.write("---")
        st.write("### About")
        st.info(
            "This enterprise-grade system extracts ingredients via OCR, normalizes them, "
            "and uses a RAG architecture with FSSAI semantic search to strictly validate compliance."
        )

    # Main Header
    st.markdown('<h1 style="text-align: center; margin-bottom: 0;">Food Ingredient Compliance Checker</h1>', unsafe_allow_html=True)
    st.markdown('<p style="text-align: center; color: #888; font-size: 1.1em; margin-bottom: 30px;">AI-Powered FSSAI Regulation Verification System</p>', unsafe_allow_html=True)

    # Main Layout
    col1, col2 = st.columns([1, 1.2], gap="large")

    with col1:
        st.markdown('<div class="glass-container">', unsafe_allow_html=True)
        st.write("### 📸 Upload Package Label")
        uploaded_file = st.file_uploader("Choose an image containing the ingredient list", type=["jpg", "jpeg", "png"])
        
        if uploaded_file is not None:
            # Display original image
            image = Image.open(uploaded_file)
            st.image(image, caption="Uploaded Package Label", use_container_width=True)
            
            # Setup process button
            if st.button("🚀 Analyze Compliance", use_container_width=True, type="primary"):
                # Save temp file for CV2 pipeline
                with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp_file:
                    tmp_path = tmp_file.name
                    image.convert('RGB').save(tmp_path)
                
                # Setup session state to store results
                with st.spinner("Extracting text and running RAG compliance checks... (This may take up to 60s)"):
                    try:
                        results = process_food_label_image(tmp_path)
                        st.session_state['analysis_results'] = results
                    except Exception as e:
                        st.error(f"Pipeline error: {str(e)}")
                    finally:
                        try:
                            os.unlink(tmp_path)
                        except:
                            pass
        st.markdown('</div>', unsafe_allow_html=True)

    # Results Column
    with col2:
        st.markdown('<div class="glass-container">', unsafe_allow_html=True)
        st.write("### 📊 Compliance Report")
        
        # Display Results if available
        if 'analysis_results' in st.session_state:
            res = st.session_state['analysis_results']
            
            if "error" in res:
                st.error(res["error"])
                if "raw_text" in res:
                    with st.expander("Show Raw OCR Output"):
                        st.code(res["raw_text"])
            else:
                # Top Level Status
                overall_status = res.get("status", "UNKNOWN")
                st.markdown(f"""
                <div style="background-color: {'rgba(235, 87, 87, 0.1)' if overall_status == 'NON-COMPLIANT' else 'rgba(33, 150, 83, 0.1)'}; 
                            padding: 20px; border-radius: 12px; margin-bottom: 20px; text-align: center; border: 1px solid {'#F44336' if overall_status == 'NON-COMPLIANT' else '#4CAF50'};">
                    <h2 style="margin:0; color: {'#F44336' if overall_status == 'NON-COMPLIANT' else '#4CAF50'};">
                        { '❌ PRODUCT NON-COMPLIANT' if overall_status == 'NON-COMPLIANT' else '✅ PRODUCT COMPLIANT' }
                    </h2>
                </div>
                """, unsafe_allow_html=True)
                
                # Raw Text Viewer
                with st.expander("📝 Extracted OCR Text", expanded=False):
                    st.write(res.get("raw_text", ""))
                    
                st.write("#### Detailed Ingredient Analysis")
                
                # Single Table Result format
                if res.get("ingredients"):
                    ing_data = res["ingredients"][0]
                    st.markdown(f"""
                    <style>
                        .compliance-table {{
                            width: 100%;
                            border-collapse: collapse;
                            margin: 20px 0;
                            font-size: 0.95em;
                            color: #FAFAFA;
                            background: rgba(30, 30, 35, 0.6);
                            border-radius: 8px;
                            overflow: hidden;
                        }}
                        .compliance-table th, .compliance-table td {{
                            border: 1px solid rgba(255,255,255,0.1);
                            padding: 16px;
                            text-align: left;
                            vertical-align: top;
                        }}
                        .compliance-table th {{
                            background-color: rgba(255, 255, 255, 0.1);
                            font-weight: bold;
                            color: #FFFFFF;
                        }}
                    </style>
                    <table class="compliance-table">
                        <thead>
                            <tr>
                                <th>Ingredient</th>
                                <th>Status</th>
                                <th>Prohibited Ingredient</th>
                                <th>Reason</th>
                            </tr>
                        </thead>
                        <tbody>
                            <tr>
                                <td style="width: 35%; line-height: 1.5;">{ing_data['ingredient']}</td>
                                <td style="width: 15%;">{get_status_element(ing_data['status'])}</td>
                                <td style="width: 20%;">{ing_data.get('prohibited_ingredient', 'None')}</td>
                                <td style="width: 30%; line-height: 1.5;">{ing_data['reason']}</td>
                            </tr>
                        </tbody>
                    </table>
                    """, unsafe_allow_html=True)
                        
                # Metrics Box
                st.write("---")
                metrics = res.get("metrics", {})
                cols = st.columns(4)
                cols[0].metric("OCR Latency", f"{metrics.get('t_ocr', 0)}s")
                cols[1].metric("Norm Latency", f"{metrics.get('t_norm', 0)}s")
                cols[2].metric("RAG+LLM", f"{metrics.get('t_rag_llm', 0)}s")
                cols[3].metric("Total Time", f"{metrics.get('t_total', 0)}s")

        else:
            # Placeholder waiting state
            st.info("Upload an image and run analysis to view the compliance report here.")
            
            # Show example wireframe structure
            st.image("https://via.placeholder.com/600x400/1E1E23/333333?text=Awaiting+Package+Scan", use_container_width=True)

        st.markdown('</div>', unsafe_allow_html=True)

if __name__ == "__main__":
    main()
