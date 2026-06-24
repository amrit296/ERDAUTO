import streamlit as st
import streamlit.components.v1 as components
import os
import json
import erd_agent

st.set_page_config(
    page_title="ERD Architect",
    page_icon="🏗️",
    layout="wide"
)

st.title("🏗️ ERD Architect")
st.markdown("Describe your business system and let the AI architect your complete data platform.")

# Sidebar settings (optional, to override defaults)
with st.sidebar:
    st.header("Settings")
    ollama_url = st.text_input("Ollama URL", value=erd_agent.OLLAMA)
    model_name = st.text_input("Model Name", value=erd_agent.MODEL)
    
    # Update global variables in erd_agent
    erd_agent.OLLAMA = ollama_url
    erd_agent.MODEL = model_name

prompt = st.text_area(
    "Business Description",
    height=150,
    placeholder="E.g., An e-commerce platform that sells electronics online. We have to manage the inventory and sales of the products. We also have to manage the customer and order details. We want to know our daily revenue, top selling products, and active users."
)

if st.button("Generate Architecture", type="primary"):
    if not prompt.strip():
        st.warning("Please enter a business description to proceed.")
    else:
        try:
            with st.status("Generating Data Architecture...", expanded=True) as status:
                st.write("🏃 **Step 1:** Running Layer 1 (Value Drivers)...")
                l1 = erd_agent.run_l1(prompt)
                
                st.write("🏃 **Step 2:** Running Layer 2 (Business Capabilities)...")
                l2 = erd_agent.run_l2(prompt, l1)
                
                st.write("🏃 **Step 3:** Running Layer 3 (Data Distribution & Relationships)...")
                l3 = erd_agent.run_l3(prompt, l1, l2)
                
                st.write("🏃 **Step 4:** Running Layer 4 (SQL DDL Generation)...")
                sql = erd_agent.run_l4(prompt, l1, l2, l3)
                
                st.write("📦 Generating output files...")
                base = os.path.dirname(os.path.abspath(__file__))
                fname = erd_agent.get_filename(sql)
                stem = fname.replace(".sql", "")
                
                sql_path = os.path.join(base, fname)
                json_path = os.path.join(base, f"{stem}_architecture.json")
                html_path = os.path.join(base, f"{stem}_report.html")
                
                # Save files to disk
                erd_agent.save(sql_path, sql)
                arch_json_str = json.dumps({"l1": l1, "l2": l2, "l3": l3}, indent=2, ensure_ascii=False)
                erd_agent.save(json_path, arch_json_str)
                
                html_content = erd_agent.build_html(l1, l2, l3, sql, l1.get("business_name", "System"))
                erd_agent.save(html_path, html_content)
                
                status.update(label="Architecture generated successfully!", state="complete", expanded=False)
            
            st.success(f"Successfully generated architecture for: **{l1.get('business_name', 'System')}**")
            
            # Download buttons
            col1, col2, col3 = st.columns(3)
            with col1:
                st.download_button(
                    label="⬇️ Download SQL DDL",
                    data=sql,
                    file_name=fname,
                    mime="text/plain"
                )
            with col2:
                st.download_button(
                    label="⬇️ Download Architecture JSON",
                    data=arch_json_str,
                    file_name=f"{stem}_architecture.json",
                    mime="application/json"
                )
            with col3:
                st.download_button(
                    label="⬇️ Download HTML Report",
                    data=html_content,
                    file_name=f"{stem}_report.html",
                    mime="text/html"
                )
            
            st.markdown("---")
            st.markdown("### HTML Report Preview")
            # Display HTML report inside Streamlit
            components.html(html_content, height=800, scrolling=True)
            
        except Exception as e:
            st.error(f"An error occurred during generation: {e}")
