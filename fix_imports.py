#!/usr/bin/env python3
"""
Fix relative imports in the refactored code to use absolute imports.
This script modifies all Python files in the src directory.
"""

import os
import re
from pathlib import Path

def fix_imports_in_file(file_path):
    """Fix relative imports in a file."""
    with open(file_path, 'r', encoding='utf-8') as f:
        content = f.read()
    
    content = re.sub(r'from \.\.([\w\.]+) import', r'from \1 import', content)
    content = re.sub(r'from \.([\w\.]+) import', r'from processors.\1 import', content)
    
    if 'sys.path.append' not in content:
        import_section_end = content.find('class ') if 'class ' in content else content.find('def ') if 'def ' in content else len(content)
        import_section = content[:import_section_end]
        
        if import_section_end > 0:
            path_append = '\nimport sys\nimport os\nsys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))\n\n'
            
            last_import_pos = max(
                import_section.rfind('import '),
                import_section.rfind('from ')
            )
            
            if last_import_pos > 0:
                last_import_end = import_section.find('\n', last_import_pos)
                if last_import_end > 0:
                    content = content[:last_import_end+1] + path_append + content[last_import_end+1:]
    
    with open(file_path, 'w', encoding='utf-8') as f:
        f.write(content)
    
    return True

def fix_imports_in_directory(directory):
    """Fix imports in all Python files in a directory."""
    fixed_files = []
    for root, _, files in os.walk(directory):
        for file in files:
            if file.endswith('.py'):
                file_path = os.path.join(root, file)
                if fix_imports_in_file(file_path):
                    fixed_files.append(file_path)
    
    return fixed_files

if __name__ == '__main__':
    src_dir = Path(__file__).parent / 'src'
    fixed_files = fix_imports_in_directory(src_dir)
    
    print(f"Fixed imports in {len(fixed_files)} files:")
    for file in fixed_files:
        print(f"  - {file}")
