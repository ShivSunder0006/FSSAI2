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
        return f'<div style="text-align: left;"><span style="font-size: 24px; color: #4CAF50;">✅</span><br/><span style="color: black; font-weight: 500;">Permitted</span></div>'
    elif 'restrict' in status_lower:
        return f'<div style="text-align: left;"><span style="font-size: 24px; color: #FF9800;">⚠️</span><br/><span style="color: black; font-weight: 500;">Restricted</span></div>'
    elif 'prohibit' in status_lower or 'ban' in status_lower:
        return f'<div style="text-align: left;"><span style="font-size: 24px; color: #F44336;">❌</span><br/><span style="color: black; font-weight: 500;">Prohibited</span></div>'
    else:
        return f'<div style="text-align: left;"><span style="font-size: 24px; color: #9E9E9E;">❓</span><br/><span style="color: black; font-weight: 500;">Unknown</span></div>'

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
                
                # Raw Text Viewer & Corrections
                with st.expander("📝 Extracted OCR Text & Corrections", expanded=False):
                    st.write(res.get("raw_text", ""))
                    st.markdown("---")
                    st.write("##### ✍️ Suggest Correction")
                    st.caption("If the OCR misread an ingredient, teach the system the correct mapping.")
                    
                    with st.form("correction_form"):
                        col_a, col_b = st.columns(2)
                        with col_a:
                            bad_text = st.text_input("Incorrect OCR String (e.g. 'sugr')")
                        with col_b:
                            good_text = st.text_input("Correct Ingredient (e.g. 'sugar')")
                        
                        submitted = st.form_submit_button("Submit Correction", type="primary")
                        if submitted:
                            if bad_text and good_text:
                                from knowledge_base.synonyms import add_synonym
                                success, msg = add_synonym(bad_text, good_text)
                                if success:
                                    st.success(msg)
                                else:
                                    st.error(msg)
                            else:
                                st.warning("Please provide both the incorrect and correct text.")
                                
                # FOPL Analysis Display
                if "fopl" in res and "error" not in res.get("fopl", {}):
                    fopl = res["fopl"]
                    st.write("#### ⚠️ Front-of-Pack Labeling (HFSS)")
                    if fopl.get("is_hfss"):
                        st.warning("⚠️ This product is classified as HFSS (High in Fat, Salt, or Sugar).")
                        
                        f1, f2, f3 = st.columns(3)
                        if fopl.get("high_sugar"):
                            f1.error(f"High Sugar ({fopl.get('sugar_value', 'Unknown')})")
                        else:
                            f1.success(f"Normal Sugar ({fopl.get('sugar_value', 'Unknown')})")
                            
                        if fopl.get("high_salt"):
                            f2.error(f"High Salt ({fopl.get('sodium_value', 'Unknown')})")
                        else:
                            f2.success(f"Normal Salt ({fopl.get('sodium_value', 'Unknown')})")
                            
                        if fopl.get("high_fat"):
                            f3.error(f"High Saturated Fat ({fopl.get('fat_value', 'Unknown')})")
                        else:
                            f3.success(f"Normal Fat ({fopl.get('fat_value', 'Unknown')})")
                            
                        st.info(f"**Reasoning:** {fopl.get('explanation', '')}")
                    else:
                        st.success("✅ This product does not trigger HFSS warnings.")
                        st.info(f"**Reasoning:** {fopl.get('explanation', '')}")
                        
                st.write("#### Detailed Ingredient Analysis")
                
                # Single Row Mockup Design
                if res.get("ingredients") and len(res["ingredients"]) > 0:
                    ing_data = res["ingredients"][0]
                    # Simulate the PDF icon wrapper in the reason if a citation exists
                    reason_text = ing_data.get('reason', 'None')
                    if "(Source" in reason_text or "Compendium" in reason_text:
                        reason_text = reason_text.replace("(Source:", "<br/><br/><span style='background:#E0E0E0; padding:2px 8px; border-radius:12px; font-size:12px;'>📄 ").replace(")", "</span>")
                    elif "Chapter" in reason_text or "Policy" in reason_text:
                        # Just a generic fallback injection for the PDF look
                        reason_text = reason_text + "<br/><br/><span style='background:#E0E0E0; padding:2px 8px; border-radius:12px; font-size:12px;'>📄 FSSAI Policy Document</span>"

                    st.markdown(f"""
                    <style>
                        .mockup-table {{
                            width: 100%;
                            border-collapse: collapse;
                            margin: 20px 0;
                            font-size: 0.95em;
                            color: #000000;
                            background: #FFFFFF;
                        }}
                        .mockup-table th, .mockup-table td {{
                            border: 1px solid #000000;
                            padding: 16px;
                            text-align: left;
                            vertical-align: top;
                        }}
                        .mockup-table th {{
                            background-color: #FFFFFF;
                            font-weight: bold;
                            text-align: center;
                            font-size: 1.05em;
                        }}
                    </style>
                    <table class="mockup-table">
                        <thead>
                            <tr>
                                <th>Ingredient</th>
                                <th>Status</th>
                                <th>Prohibited<br/>Ingredient</th>
                                <th>Reason</th>
                            </tr>
                        </thead>
                        <tbody>
                            <tr>
                                <td style="width: 35%; line-height: 1.5;">{ing_data.get('ingredient', 'Unknown')}</td>
                                <td style="width: 15%;">{get_status_element(ing_data.get('status', 'UNKNOWN'))}</td>
                                <td style="width: 20%;">{ing_data.get('prohibited_ingredient', 'None')}</td>
                                <td style="width: 30%; line-height: 1.5;">{reason_text}</td>
                            </tr>
                        </tbody>
                    </table>
                    """, unsafe_allow_html=True)
                        
                # Metrics Box
                st.write("---")
                metrics = res.get("metrics", {})
                cols = st.columns(5)
                cols[0].metric("API Hits", f"{metrics.get('api_calls', 0)}")
                cols[1].metric("OCR Latency", f"{metrics.get('t_ocr', 0)}s")
                cols[2].metric("VLM/Norm Latency", f"{metrics.get('t_norm', 0)}s")
                cols[3].metric("RAG+LLM", f"{metrics.get('t_rag_llm', 0)}s")
                cols[4].metric("Total Time", f"{metrics.get('t_total', 0)}s")

        else:
            # Placeholder waiting state
            st.info("Upload an image and run analysis to view the compliance report here.")
            
            # Show example wireframe structure
            st.image("https://via.placeholder.com/600x400/1E1E23/333333?text=Awaiting+Package+Scan", use_container_width=True)

        st.markdown('</div>', unsafe_allow_html=True)

if __name__ == "__main__":
    main()
