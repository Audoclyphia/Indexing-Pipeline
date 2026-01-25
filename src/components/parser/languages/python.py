from src.schemas.node import Node, NodeKind
from src.schemas.relation import Relation
from src.components.parser.base import ParserBase, ParserResult
import re
from tree_sitter import Language, Parser
import tree_sitter_python as tspython
from typing import List, Dict, Tuple

class PythonParser(ParserBase):
    
    # Filter out common built-ins to keep the KG focused on project logic
    BUILTIN_BLACKLIST = {
        'print', 'len', 'range', 'str', 'int', 'dict', 'list', 'set', 'tuple', 
        'enumerate', 'zip', 'getattr', 'setattr', 'hasattr', 'isinstance', 'super'
    }

    def parse(self, file_path: str, content: str, name: str) -> ParserResult:
        try:
            PY_LANGUAGE = Language(tspython.language())
            parser = Parser(PY_LANGUAGE)
            bytes_content = content.encode("utf8")
            tree = parser.parse(bytes_content)

            def get_text(node):
                return bytes_content[node.start_byte:node.end_byte].decode("utf8")

            nodes: List[Node] = []
            relations: List[Relation] = []
            
            # Map names to URIs within this file scope for local resolution
            local_scope: Dict[str, str] = {} 

            # Create Root File Node
            file_uri = self._make_stable_uri(file_path=file_path, kind="FILE", name=name)
            nodes.append(Node(
                uri=file_uri, name=name, kind=NodeKind("FILE"),
                file_path=file_path, language="python", code_snippet=content
            ))

            # --- Pass 1: Node Discovery & Structural Hierarchy ---
            # This pass builds the "CONTAINS" tree (File -> Class -> Function)
            def discover_nodes(cursor, parent_uri):
                for child in cursor.children:
                    current_uri = parent_uri
                    
                    if child.type == "class_definition":
                        c_name = get_text(child.child_by_field_name("name"))
                        current_uri = self._make_stable_uri(file_path=file_path, kind="CLASS", name=c_name)
                        
                        nodes.append(Node(
                            uri=current_uri, name=c_name, kind=NodeKind("CLASS"),
                            file_path=file_path, language="python", code_snippet=get_text(child)
                        ))
                        local_scope[c_name] = current_uri
                        relations.append(Relation(src=parent_uri, dst=current_uri, type="CONTAINS"))
                        
                    elif child.type == "function_definition":
                        f_name = get_text(child.child_by_field_name("name"))
                        is_ep, method = self._check_is_endpoint(child, get_text)
                        
                        kind = "ENDPOINT" if is_ep else "FUNCTION"
                        disp_name = f"{f_name} [{method.upper()}]" if is_ep else f_name
                        
                        current_uri = self._make_stable_uri(file_path=file_path, kind=kind, name=f_name)
                        nodes.append(Node(
                            uri=current_uri, name=disp_name, kind=NodeKind(kind),
                            file_path=file_path, language="python", code_snippet=get_text(child)
                        ))
                        local_scope[f_name] = current_uri
                        relations.append(Relation(src=parent_uri, dst=current_uri, type="CONTAINS"))

                    discover_nodes(child, current_uri)

            discover_nodes(tree.root_node, file_uri)

            # --- Pass 2: Logic & Dependency Extraction ---
            self._extract_logic_relations(tree.root_node, file_uri, get_text, relations, local_scope)

            print(relations)
            pass

        except Exception as e:
            print(f"Error: {e}")
            pass

    def _extract_logic_relations(self, root_node, file_uri, get_text, relations, scope):
        stack = [(root_node, file_uri)]
        
        while stack:
            node, context_uri = stack.pop()

            # 1. Inheritance
            if node.type == "class_definition":
                context_uri = scope.get(get_text(node.child_by_field_name("name")), context_uri)
                bases = node.child_by_field_name("superclasses")
                if bases:
                    for base in bases.children:
                        if base.type in ("identifier", "attribute"):
                            base_name = get_text(base)
                            relations.append(Relation(
                                src=context_uri, 
                                dst=scope.get(base_name, f"external://{base_name}"), 
                                type="INHERITS"
                            ))

            # 2. Imports (Dependency Mapping)
            elif node.type in ("import_statement", "import_from_statement"):
                module_node = node.child_by_field_name("module_name") if node.type == "import_from_statement" else None
                # Simplification: treat all imports as File-level dependencies
                dep_name = get_text(module_node) if module_node else get_text(node)
                relations.append(Relation(src=file_uri, dst=f"external://{dep_name}", type="DEPENDS_ON"))

            # 3. Functional Calls
            elif node.type == "call":
                func_node = node.child_by_field_name("function")
                if func_node:
                    call_name = get_text(func_node).split('.')[-1] # Handle self.method -> method
                    if call_name not in self.BUILTIN_BLACKLIST:
                        relations.append(Relation(
                            src=context_uri,
                            dst=scope.get(call_name, f"symbol://{call_name}"),
                            type="CALLS"
                        ))

            # Update context_uri for nested traversal
            child_context = context_uri
            if node.type == "function_definition":
                child_context = scope.get(get_text(node.child_by_field_name("name")), context_uri)

            for child in reversed(node.children):
                stack.append((child, child_context))

    def _check_is_endpoint(self, node, get_text_fn):
        parent = node.parent
        if not parent or parent.type != 'decorated_definition':
            return False, ""
        for child in parent.children:
            if child.type == 'decorator':
                text = get_text_fn(child).lower()
                for p in ['get', 'post', 'put', 'delete', 'patch', 'route']:
                    if re.search(rf"(\.|\@){p}\b", text): return True, p
        return False, ""