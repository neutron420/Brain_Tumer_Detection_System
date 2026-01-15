"""
Extract figure references from PDF to identify missing figures
"""
import PyPDF2
import re
import os

pdf_path = os.path.join(os.path.dirname(__file__), "fnsd.pdf")

if not os.path.exists(pdf_path):
    print(f"PDF not found at: {pdf_path}")
    exit(1)

print("=" * 70)
print("Extracting Figure References from PDF")
print("=" * 70)

try:
    with open(pdf_path, 'rb') as file:
        pdf_reader = PyPDF2.PdfReader(file)
        num_pages = len(pdf_reader.pages)
        
        print(f"\nTotal pages: {num_pages}\n")
        
        all_text = ""
        figure_refs = []
        
        for page_num in range(num_pages):
            page = pdf_reader.pages[page_num]
            text = page.extract_text()
            all_text += text + "\n"
            
            # Find figure references
            # Patterns: "Figure 1", "Fig. 1", "FIGURE 1", "Fig 1", etc.
            patterns = [
                r'[Ff]igure\s+(\d+)',
                r'[Ff]ig\.?\s+(\d+)',
                r'[Ff]IGURE\s+(\d+)',
            ]
            
            for pattern in patterns:
                matches = re.finditer(pattern, text)
                for match in matches:
                    fig_num = int(match.group(1))
                    if fig_num not in [ref[0] for ref in figure_refs]:
                        figure_refs.append((fig_num, page_num + 1, match.group(0)))
        
        # Sort by figure number
        figure_refs.sort(key=lambda x: x[0])
        
        print("Found Figure References:")
        print("-" * 70)
        for fig_num, page, ref_text in figure_refs:
            print(f"  {ref_text} - Page {page}")
        
        print(f"\nTotal unique figures referenced: {len(figure_refs)}")
        
        # Check which figures exist
        figures_dir = os.path.join(os.path.dirname(__file__), "research_figures")
        existing_figures = []
        if os.path.exists(figures_dir):
            for file in os.listdir(figures_dir):
                if file.startswith("Figure") and file.endswith(".png"):
                    # Extract number from filename
                    match = re.search(r'Figure[_\s]*(\d+)', file, re.IGNORECASE)
                    if match:
                        existing_figures.append(int(match.group(1)))
        
        existing_figures = sorted(set(existing_figures))
        
        print("\n" + "=" * 70)
        print("Figure Status:")
        print("=" * 70)
        print(f"\nExisting figures: {sorted(existing_figures)}")
        
        referenced_figures = sorted([ref[0] for ref in figure_refs])
        print(f"Referenced in PDF: {referenced_figures}")
        
        missing = [f for f in referenced_figures if f not in existing_figures]
        if missing:
            print(f"\n❌ MISSING FIGURES: {missing}")
        else:
            print("\n✅ All referenced figures exist!")
        
        # Also show figures that exist but aren't referenced
        extra = [f for f in existing_figures if f not in referenced_figures]
        if extra:
            print(f"\n⚠️  Extra figures (not in PDF): {extra}")
        
        print("\n" + "=" * 70)
        
except Exception as e:
    print(f"Error reading PDF: {e}")
    print("\nTrying alternative method...")
    
    # Alternative: try pdfplumber if available
    try:
        import pdfplumber
        with pdfplumber.open(pdf_path) as pdf:
            all_text = ""
            for page in pdf.pages:
                all_text += page.extract_text() + "\n"
            
            # Find figure references
            patterns = [
                r'[Ff]igure\s+(\d+)',
                r'[Ff]ig\.?\s+(\d+)',
                r'[Ff]IGURE\s+(\d+)',
            ]
            
            figure_refs = []
            for pattern in patterns:
                matches = re.finditer(pattern, all_text)
                for match in matches:
                    fig_num = int(match.group(1))
                    if fig_num not in [ref[0] for ref in figure_refs]:
                        figure_refs.append((fig_num, match.group(0)))
            
            figure_refs.sort(key=lambda x: x[0])
            
            print("\nFound Figure References:")
            for fig_num, ref_text in figure_refs:
                print(f"  {ref_text}")
            
    except ImportError:
        print("Please install PyPDF2 or pdfplumber: pip install PyPDF2 pdfplumber")
    except Exception as e2:
        print(f"Alternative method also failed: {e2}")

