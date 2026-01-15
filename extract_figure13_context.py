"""
Extract context around Figure 13 to understand what it should contain
"""
import PyPDF2
import re
import os

pdf_path = os.path.join(os.path.dirname(__file__), "fnsd.pdf")

try:
    with open(pdf_path, 'rb') as file:
        pdf_reader = PyPDF2.PdfReader(file)
        
        # Extract text from page 5 (where Fig. 13 is mentioned)
        page_5 = pdf_reader.pages[4]  # 0-indexed
        text = page_5.extract_text()
        
        print("=" * 70)
        print("Context around Figure 13 (Page 5):")
        print("=" * 70)
        print(text)
        
        # Also check page 6
        if len(pdf_reader.pages) > 5:
            page_6 = pdf_reader.pages[5]
            text6 = page_6.extract_text()
            print("\n" + "=" * 70)
            print("Page 6 content:")
            print("=" * 70)
            print(text6)
            
except Exception as e:
    print(f"Error: {e}")
    # Try pdfplumber
    try:
        import pdfplumber
        with pdfplumber.open(pdf_path) as pdf:
            if len(pdf.pages) >= 5:
                page5 = pdf.pages[4]
                text = page5.extract_text()
                print("=" * 70)
                print("Context around Figure 13 (Page 5):")
                print("=" * 70)
                print(text)
                
                if len(pdf.pages) > 5:
                    page6 = pdf.pages[5]
                    text6 = page6.extract_text()
                    print("\n" + "=" * 70)
                    print("Page 6 content:")
                    print("=" * 70)
                    print(text6)
    except:
        print("Could not extract text from PDF")

