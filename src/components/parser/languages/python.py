from src.schemas.node import Node, NodeKind
from src.schemas.relation import Relation
from src.schemas.relation import UnClearRelation
from src.components.parser.base import ParserBase, ParserResult
import re
from tree_sitter import Language, Parser
import tree_sitter_python as tspython
from typing import List, Dict, Tuple
from src.core.config import Settings

class PythonParser(ParserBase):
    
    # Filter out common built-ins to keep the KG focused on project logic
    BUILTIN_BLACKLIST = {
        'print', 'len', 'range', 'str', 'int', 'dict', 'list', 'set', 'tuple', 
        'enumerate', 'zip', 'getattr', 'setattr', 'hasattr', 'isinstance', 'super'
    }
    
    def __init__(self, config: Settings):
        super().__init__(config)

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
            
            # Create Root File Node
            file_uri = self._make_stable_uri(file_path=file_path, kind="FILE", name=name)
            
            path_parts = file_path.split('/')
            
            for i in range(0, len(path_parts)):
                if (i != len(path_parts) - 1):
                    dir_name = path_parts[i]
                    current_uri = self._make_stable_uri(file_path='/'.join(path_parts[:i+1]), kind="MODULE", name=dir_name)
                    
                    if not any(n.uri == current_uri for n in nodes):
                        nodes.append(Node(
                            uri=current_uri, repo_id=self.repo_id, name=dir_name, kind=NodeKind("MODULE"),
                            file_path='/'.join(path_parts[:i+1])
                        ))
                else:
                    current_uri = file_uri
                    
                if i > 0:
                    parent_dir_uri = self._make_stable_uri(file_path='/'.join(path_parts[:i]), kind="MODULE", name=path_parts[i-1])
                    relations.append(Relation(src=parent_dir_uri, dst=current_uri, type="CONTAINS"))
                
                    
            
            # Map names to URIs within this file scope for local resolution
            local_scope: Dict[str, str] = {} 

            file_signature_snippet = self._strip_python_implementations(content, keep_class_members=False)

            
            nodes.append(Node(
                uri=file_uri, repo_id=self.repo_id, name=name, kind=NodeKind("FILE"),
                file_path=file_path, language="python", code_snippet=file_signature_snippet,
                code_hash=self.compute_code_hash(file_signature_snippet)
            ))

            # --- Pass 1: Node Discovery & Structural Hierarchy ---
            # This pass builds the "CONTAINS" tree (File -> Class -> Function)
            def discover_nodes(cursor, parent_uri, parent_name=""):
                for child in cursor.children:
                    current_uri = parent_uri
                    current_name = parent_name
                    
                    if child.type == "class_definition":
                        c_name = get_text(child.child_by_field_name("name"))
                        current_uri = self._make_stable_uri(file_path=file_path, kind="CLASS", name=c_name)
                        current_name = c_name
                        class_code = get_text(child)
                        class_signature_snippet = self._strip_python_implementations(class_code, keep_class_members=True)
                        
                        nodes.append(Node(
                            uri=current_uri, repo_id=self.repo_id, name=c_name, kind=NodeKind("CLASS"),
                            file_path=file_path, language="python", code_snippet=class_signature_snippet,
                            code_hash=self.compute_code_hash(class_signature_snippet),
                            metadata={"start_line": child.start_point[0] + 1, "end_line": child.end_point[0] + 1}
                        ))
                        local_scope[c_name] = current_uri
                        relations.append(Relation(src=parent_uri, dst=current_uri, type="CONTAINS"))
                        
                    elif child.type == "function_definition":
                        if self._is_abstract_python_method(child, get_text):
                            continue
                        if self._is_in_interface_like_python_class(child, get_text):
                            continue

                        f_name = get_text(child.child_by_field_name("name"))
                        is_ep, method, ep_url = self._check_is_endpoint(child, get_text)
                        
                        kind = "ENDPOINT" if is_ep else "FUNCTION"
                        disp_name = f"{f_name} [{method.upper()}]" if is_ep else f_name
                        
                        # Include parent class name to make URI unique
                        unique_name = f"{parent_name}.{f_name}" if parent_name else f_name
                        current_uri = self._make_stable_uri(file_path=file_path, kind=kind, name=unique_name)
                        
                        metadata = {"start_line": child.start_point[0] + 1, "end_line": child.end_point[0] + 1}
                        if is_ep:
                            metadata["http_method"] = method.upper()
                            if ep_url:
                                metadata["url"] = ep_url
                        
                        params = self._extract_python_params(child, get_text)
                        if params:
                            metadata["parameters"] = params
                        
                        nodes.append(Node(
                            uri=current_uri, repo_id=self.repo_id, name=disp_name, kind=NodeKind(kind),
                            file_path=file_path, language="python", code_snippet=get_text(child),
                            code_hash=self.compute_code_hash(get_text(child)),
                            metadata=metadata
                        ))
                        local_scope[f_name] = current_uri
                        relations.append(Relation(src=parent_uri, dst=current_uri, type="CONTAINS"))

                    discover_nodes(child, current_uri, current_name)

            discover_nodes(tree.root_node, file_uri, "")

            # --- Pass 2: Logic & Dependency Extraction ---
            unclear_relations, extra_relations = self._extract_logic_relations(tree.root_node, file_uri, get_text, name, local_scope)
            
            relations.extend(extra_relations)
            
            return ParserResult(nodes = nodes, relations = relations, unclear_relations = unclear_relations)

        except Exception as e:
            print(f"Error: {e}")
            pass

    def _strip_python_implementations(self, source_code: str, keep_class_members: bool = True) -> str:
        """Strip implementations while preserving signatures.

        - keep_class_members=True: preserve class members and strip function bodies to ``pass``.
        - keep_class_members=False: collapse class bodies so file snippets keep only class declarations.
        """
        try:
            py_language = Language(tspython.language())
            parser = Parser(py_language)
            source_bytes = source_code.encode("utf8")
            tree = parser.parse(source_bytes)

            replacements: List[Tuple[int, int, bytes]] = []
            stack = [tree.root_node]

            while stack:
                node = stack.pop()
                if not keep_class_members and node.type == "class_definition":
                    body = node.child_by_field_name("body")
                    if body is not None:
                        # Keep only the class header in file-level snippets.
                        replacements.append((body.start_byte, body.end_byte, b"\n"))
                        continue
                elif node.type in ("function_definition", "async_function_definition"):
                    body = node.child_by_field_name("body")
                    if body is not None:
                        replacements.append((body.start_byte, body.end_byte, b"pass"))
                        continue
                for child in node.children:
                    stack.append(child)

            if not replacements:
                return source_code

            replacements.sort(key=lambda item: item[0])

            parts: List[bytes] = []
            cursor = 0
            for start, end, replacement in replacements:
                parts.append(source_bytes[cursor:start])
                parts.append(replacement)
                cursor = end
            parts.append(source_bytes[cursor:])

            return b"".join(parts).decode("utf8")
        except Exception:
            return source_code

    def _extract_logic_relations(self, root_node, file_uri, get_text, file_name, scope):
        stack = [(root_node, file_uri)]
        realname_import = {}  # alias -> (real_name, module_dist)
        relation_mapping = []
        relations = []

        while stack:
            node, context_uri = stack.pop()

            # 1. Inheritance (Remains largely the same, but check scope)
            if node.type == "class_definition":
                class_name = get_text(node.child_by_field_name("name"))
                context_uri = scope.get(class_name, context_uri)
                bases = node.child_by_field_name("superclasses")
                if bases:
                    for base in bases.children:
                        if base.type in ("identifier", "attribute"):
                            base_name = get_text(base)
                            if base_name in realname_import:
                                real_name, dist = realname_import[base_name]
                                relation_mapping.append(
                                UnClearRelation(src=context_uri, node_name=real_name, dist=dist, type="INHERITS")
                            )
                            elif base_name in scope:
                                real_name, dist = base_name, scope.get(base_name, file_uri)
                                relations.append(Relation(src=context_uri, dst=scope.get(base_name), type="INHERITS"))
                            

            # 2. Imports 
            elif node.type == "import_from_statement":
                module_node = node.child_by_field_name("module_name")
                dep_name = get_text(module_node) if module_node else ""

                # Collect all imported symbols
                targets = []
                for child in node.children:
                    if child.type in ("identifier", "aliased_import"):
                        targets.append(child)
                    elif child.type == "dotted_name" and child != module_node:
                        targets.append(child)

                for imp in targets:
                    if imp.type == "aliased_import":
                        real_name = get_text(imp.child_by_field_name("name"))
                        alias = get_text(imp.child_by_field_name("alias"))
                    else:
                        real_name = get_text(imp)
                        alias = real_name

                    realname_import[alias] = (real_name, dep_name)
            # 3. Functional Calls (The Critical Fix)
            elif node.type == "call":
                func_node = node.child_by_field_name("function")
                if func_node:
                    line_num = node.start_point[0] + 1
                    raw_call_name = get_text(func_node)
                    call_name = raw_call_name.split('.')
                    
                    for i in range(len(call_name) - 1, -1, -1):
                        if call_name[i] not in self.BUILTIN_BLACKLIST:
                            # Priority 1: Check if it was imported
                            if call_name[i] in realname_import:
                                real_name, dist = realname_import[call_name[i]]
                                relation_mapping.append(
                                    UnClearRelation(
                                        src=context_uri,
                                        node_name=real_name,
                                        dist=dist,
                                        type="USES",
                                        line_num=line_num,
                                    )
                                )
                                break
                            
                            # Priority 2: Check if it is a local class/function defined in this file
                            elif call_name[i] in scope:
                                relations.append(
                                    Relation(
                                        src=context_uri,
                                        dst=scope.get(call_name[i]),
                                        type="USES",
                                        props={"line_num": line_num},
                                    )
                                )
                                break

            # 4. Parameter type dependencies (function → param type class)
            elif node.type == "function_definition":
                f_name = get_text(node.child_by_field_name("name"))
                func_uri = scope.get(f_name, context_uri)
                for param in self._extract_python_params(node, get_text):
                    type_name = param.get("type")
                    if not type_name:
                        continue
                    if type_name in realname_import:
                        real_name, dist = realname_import[type_name]
                        relation_mapping.append(
                            UnClearRelation(src=func_uri, node_name=real_name, dist=dist, type="USES")
                        )
                    elif type_name in scope:
                        relations.append(Relation(src=func_uri, dst=scope[type_name], type="USES"))

            # Update context for nested traversal
            child_context = context_uri
            if node.type == "function_definition":
                f_name = get_text(node.child_by_field_name("name"))
                child_context = scope.get(f_name, context_uri)
            elif node.type == "class_definition":
                c_name = get_text(node.child_by_field_name("name"))
                child_context = scope.get(c_name, context_uri)

            for child in reversed(node.children):
                stack.append((child, child_context))
                
        return relation_mapping, relations

    def _extract_python_params(self, func_node, get_text_fn) -> list:
        """Extract parameters from a Python function_definition node.
        Returns a list of dicts: [{"name": "user_id", "type": "int"}, ...]
        Skips 'self' and 'cls'.
        """
        params = []
        params_node = func_node.child_by_field_name("parameters")
        if not params_node:
            return params
        for child in params_node.children:
            if child.type == "identifier":
                name = get_text_fn(child)
                if name not in ("self", "cls"):
                    params.append({"name": name})
            elif child.type == "typed_parameter":
                # name: type
                name_node = child.child_by_field_name("name") if hasattr(child, 'child_by_field_name') else None
                type_node = child.child_by_field_name("type") if hasattr(child, 'child_by_field_name') else None
                # tree-sitter: first identifier child is name, type child is the annotation
                name = None
                type_str = None
                for sub in child.children:
                    if sub.type == "identifier" and name is None:
                        name = get_text_fn(sub)
                    elif sub.type not in ("identifier", ":", ",") and name is not None and type_str is None:
                        type_str = get_text_fn(sub)
                if name and name not in ("self", "cls"):
                    entry = {"name": name}
                    if type_str:
                        entry["type"] = type_str
                    params.append(entry)
            elif child.type == "default_parameter":
                # name = default
                name_node = child.child_by_field_name("name")
                val_node = child.child_by_field_name("value")
                if name_node:
                    name = get_text_fn(name_node)
                    if name not in ("self", "cls"):
                        entry = {"name": name}
                        if val_node:
                            entry["default"] = get_text_fn(val_node)
                        params.append(entry)
            elif child.type == "typed_default_parameter":
                # name: type = default
                name_node = child.child_by_field_name("name")
                type_node = child.child_by_field_name("type")
                val_node = child.child_by_field_name("value")
                if name_node:
                    name = get_text_fn(name_node)
                    if name not in ("self", "cls"):
                        entry = {"name": name}
                        if type_node:
                            entry["type"] = get_text_fn(type_node)
                        if val_node:
                            entry["default"] = get_text_fn(val_node)
                        params.append(entry)
            elif child.type == "list_splat_pattern":  # *args
                for sub in child.children:
                    if sub.type == "identifier":
                        params.append({"name": get_text_fn(sub), "variadic": True})
                        break
            elif child.type == "dictionary_splat_pattern":  # **kwargs
                for sub in child.children:
                    if sub.type == "identifier":
                        params.append({"name": get_text_fn(sub), "variadic": True, "keyword": True})
                        break
        return params

    def _extract_decorator_path(self, decorator_node, get_text_fn) -> str:
        """Extract the URL path string from a decorator's call arguments.
        Handles: @app.get("/path"), @router.post("/path"), @route("/path").
        """
        for child in decorator_node.children:
            if child.type == "call":
                args_node = child.child_by_field_name("arguments")
                if args_node:
                    for arg in args_node.children:
                        # First positional string argument is the path
                        if arg.type == "string":
                            val = get_text_fn(arg)
                            return val.strip('"').strip("'")
                        # keyword argument: path="/..."
                        elif arg.type == "keyword_argument":
                            key_node = arg.child_by_field_name("name")
                            val_node = arg.child_by_field_name("value")
                            if key_node and get_text_fn(key_node) == "path" and val_node:
                                val = get_text_fn(val_node)
                                return val.strip('"').strip("'")
        return ""

    def _check_is_endpoint(self, node, get_text_fn):
        """Check if function has a REST endpoint decorator.
        Returns (is_endpoint, http_method, url_path).
        """
        parent = node.parent
        if not parent or parent.type != 'decorated_definition':
            return False, "", None
        for child in parent.children:
            if child.type == 'decorator':
                text = get_text_fn(child).lower()
                for p in ['get', 'post', 'put', 'delete', 'patch', 'route']:
                    if re.search(rf"(\.\@?|\@){p}\b", text) or re.search(rf"\.{p}\b", text):
                        url = self._extract_decorator_path(child, get_text_fn)
                        return True, p, url or None
        return False, "", None

    def _is_abstract_python_method(self, node, get_text_fn) -> bool:
        """Detect @abstractmethod-decorated function definitions."""
        parent = node.parent
        if not parent or parent.type != "decorated_definition":
            return False

        for child in parent.children:
            if child.type == "decorator":
                dec_text = get_text_fn(child).lower()
                if "abstractmethod" in dec_text:
                    return True
        return False

    def _is_in_interface_like_python_class(self, node, get_text_fn) -> bool:
        """Treat Protocol/ABC-like classes as interfaces and skip their methods."""
        current = node.parent
        while current and current.type != "class_definition":
            current = current.parent

        if not current:
            return False

        bases = current.child_by_field_name("superclasses")
        if not bases:
            return False

        bases_text = get_text_fn(bases).lower()
        return (
            "protocol" in bases_text
            or "interface" in bases_text
        )