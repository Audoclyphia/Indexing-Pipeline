from src.schemas.node import Node, NodeKind
from src.schemas.relation import Relation
from src.schemas.relation import UnClearRelation
from src.components.parser.base import ParserBase, ParserResult
import re
from tree_sitter import Language, Parser
import tree_sitter_javascript as tsjavascript
from typing import List, Dict, Tuple
from src.core.config import Settings


class JavaScriptParser(ParserBase):
    
    # Filter out common built-ins to keep the KG focused on project logic
    BUILTIN_BLACKLIST = {
        'console', 'log', 'warn', 'error', 'info', 'debug',
        'JSON', 'parse', 'stringify', 'Math', 'Date', 'Array', 'Object',
        'String', 'Number', 'Boolean', 'Symbol', 'Map', 'Set', 'WeakMap', 'WeakSet',
        'Promise', 'setTimeout', 'setInterval', 'clearTimeout', 'clearInterval',
        'parseInt', 'parseFloat', 'isNaN', 'isFinite', 'encodeURI', 'decodeURI',
        'encodeURIComponent', 'decodeURIComponent', 'require', 'module', 'exports',
        'process', 'Buffer', '__dirname', '__filename', 'global',
        'undefined', 'null', 'NaN', 'Infinity', 'eval', 'Function',
        'Error', 'TypeError', 'ReferenceError', 'SyntaxError', 'RangeError',
        'document', 'window', 'navigator', 'location', 'history', 'localStorage',
        'sessionStorage', 'fetch', 'XMLHttpRequest', 'alert', 'confirm', 'prompt',
        'then', 'catch', 'finally', 'async', 'await', 'push', 'pop', 'shift',
        'unshift', 'slice', 'splice', 'map', 'filter', 'reduce', 'forEach', 'find',
        'findIndex', 'some', 'every', 'includes', 'indexOf', 'join', 'split',
        'trim', 'toLowerCase', 'toUpperCase', 'replace', 'match', 'test',
        'keys', 'values', 'entries', 'assign', 'freeze', 'seal',
        'hasOwnProperty', 'toString', 'valueOf', 'length', 'prototype'
    }
    
    def __init__(self, config: Settings):
        super().__init__(config)

    def parse(self, file_path: str, content: str, name: str) -> ParserResult:
        try:
            JS_LANGUAGE = Language(tsjavascript.language())
            parser = Parser(JS_LANGUAGE)
            bytes_content = content.encode("utf8")
            tree = parser.parse(bytes_content)

            def get_text(node):
                return bytes_content[node.start_byte:node.end_byte].decode("utf8")

            nodes: List[Node] = []
            relations: List[Relation] = []
            
            # --- map variable/field name to type name ---
            var_types: Dict[str, str] = {}
            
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

            nodes.append(Node(
                uri=file_uri, repo_id=self.repo_id, name=name, kind=NodeKind("FILE"),
                file_path=file_path, language="javascript", code_snippet=content,
                code_hash=self.compute_code_hash(content)
            ))

            # --- Pass 1: Node Discovery & Structural Hierarchy ---
            # This pass builds the "CONTAINS" tree and collects variable/field types
            def discover_nodes(cursor, parent_uri, parent_name=""):
                for child in cursor.children:
                    current_uri = parent_uri
                    current_name = parent_name
                    
                    # Handle class declarations
                    if child.type == "class_declaration":
                        c_name_node = child.child_by_field_name("name")
                        if c_name_node:
                            c_name = get_text(c_name_node)
                            current_uri = self._make_stable_uri(file_path=file_path, kind="CLASS", name=c_name)
                            current_name = c_name
                            
                            nodes.append(Node(
                                uri=current_uri, repo_id=self.repo_id, name=c_name, kind=NodeKind("CLASS"),
                                file_path=file_path, language="javascript", code_snippet=get_text(child),
                                code_hash=self.compute_code_hash(get_text(child)),
                                metadata={"start_line": child.start_point[0] + 1, "end_line": child.end_point[0] + 1}
                            ))
                            local_scope[c_name] = current_uri
                            relations.append(Relation(src=parent_uri, dst=current_uri, type="CONTAINS"))
                    
                    # Handle class expressions (const MyClass = class { ... })
                    elif child.type == "class":
                        c_name_node = child.child_by_field_name("name")
                        if c_name_node:
                            c_name = get_text(c_name_node)
                            current_uri = self._make_stable_uri(file_path=file_path, kind="CLASS", name=c_name)
                            current_name = c_name
                            
                            nodes.append(Node(
                                uri=current_uri, repo_id=self.repo_id, name=c_name, kind=NodeKind("CLASS"),
                                file_path=file_path, language="javascript", code_snippet=get_text(child),
                                code_hash=self.compute_code_hash(get_text(child)),
                                metadata={"start_line": child.start_point[0] + 1, "end_line": child.end_point[0] + 1}
                            ))
                            local_scope[c_name] = current_uri
                            relations.append(Relation(src=parent_uri, dst=current_uri, type="CONTAINS"))
                        
                    # Handle function declarations
                    elif child.type == "function_declaration":
                        f_name_node = child.child_by_field_name("name")
                        if f_name_node:
                            f_name = get_text(f_name_node)
                            is_ep, method = self._check_is_endpoint(child, get_text)
                            
                            kind = "ENDPOINT" if is_ep else "FUNCTION"
                            disp_name = f"{f_name} [{method.upper()}]" if is_ep else f_name
                            
                            # Include parent class name to make URI unique
                            unique_name = f"{parent_name}.{f_name}" if parent_name else f_name
                            current_uri = self._make_stable_uri(file_path=file_path, kind=kind, name=unique_name)
                            nodes.append(Node(
                                uri=current_uri, repo_id=self.repo_id, name=disp_name, kind=NodeKind(kind),
                                file_path=file_path, language="javascript", code_snippet=get_text(child),
                                code_hash=self.compute_code_hash(get_text(child)),
                                metadata={"start_line": child.start_point[0] + 1, "end_line": child.end_point[0] + 1}
                            ))
                            local_scope[f_name] = current_uri
                            relations.append(Relation(src=parent_uri, dst=current_uri, type="CONTAINS"))
                    
                    # Handle function expressions (including callbacks like function() {})
                    elif child.type in ("function", "function_expression"):
                        # Function expression (named or anonymous)
                        # For function_expression, the name is a direct identifier child, not via field
                        f_name = None
                        if child.type == "function_expression":
                            # Look for identifier child (the function name)
                            for subchild in child.children:
                                if subchild.type == "identifier":
                                    f_name = get_text(subchild)
                                    break
                        else:
                            # For "function" type, use field name
                            f_name_node = child.child_by_field_name("name")
                            if f_name_node:
                                f_name = get_text(f_name_node)
                        
                        if not f_name:
                            # Anonymous function: generate a unique name based on location
                            f_name = f"anonymous_{child.start_byte}"
                        
                        is_ep, method = self._check_is_endpoint(child, get_text)
                        
                        kind = "ENDPOINT" if is_ep else "FUNCTION"
                        disp_name = f"{f_name} [{method.upper()}]" if is_ep else f_name
                        
                        unique_name = f"{parent_name}.{f_name}" if parent_name else f_name
                        current_uri = self._make_stable_uri(file_path=file_path, kind=kind, name=unique_name)
                        nodes.append(Node(
                            uri=current_uri, repo_id=self.repo_id, name=disp_name, kind=NodeKind(kind),
                            file_path=file_path, language="javascript", code_snippet=get_text(child),
                            code_hash=self.compute_code_hash(get_text(child)),
                            metadata={"start_line": child.start_point[0] + 1, "end_line": child.end_point[0] + 1}
                        ))
                        # Only store named functions in local_scope
                        if f_name and not f_name.startswith("anonymous_"):
                            local_scope[f_name] = current_uri
                        relations.append(Relation(src=parent_uri, dst=current_uri, type="CONTAINS"))
                    
                    # Handle method definitions in classes
                    elif child.type == "method_definition":
                        m_name_node = child.child_by_field_name("name")
                        if m_name_node:
                            m_name = get_text(m_name_node)
                            is_ep, method = self._check_is_endpoint(child, get_text)
                            
                            kind = "ENDPOINT" if is_ep else "FUNCTION"
                            disp_name = f"{m_name} [{method.upper()}]" if is_ep else m_name
                            
                            # Include parent class name to make URI unique
                            unique_name = f"{parent_name}.{m_name}" if parent_name else m_name
                            current_uri = self._make_stable_uri(file_path=file_path, kind=kind, name=unique_name)
                            nodes.append(Node(
                                uri=current_uri, repo_id=self.repo_id, name=disp_name, kind=NodeKind(kind),
                                file_path=file_path, language="javascript", code_snippet=get_text(child),
                                code_hash=self.compute_code_hash(get_text(child)),
                                metadata={"start_line": child.start_point[0] + 1, "end_line": child.end_point[0] + 1}
                            ))
                            local_scope[m_name] = current_uri
                            relations.append(Relation(src=parent_uri, dst=current_uri, type="CONTAINS"))
                    
                    # --- Handle field definitions (class fields) ---
                    elif child.type == "field_definition":
                        # Class field: e.g., jwtService = new JwtService()
                        name_node = child.child_by_field_name("name")
                        value_node = child.child_by_field_name("value")
                        if name_node and value_node:
                            field_name = get_text(name_node)
                            # Check if the value is a new expression
                            if value_node.type == "new_expression":
                                constructor = value_node.child_by_field_name("constructor")
                                if constructor:
                                    type_name = get_text(constructor).split('(')[0].strip()
                                    var_types[field_name] = type_name
                            # Also handle simple assignments like this.jwtService = jwtService
                            # (could be extended, but for now focus on new expressions)
                    
                    # --- Handle variable declarators with new expressions ---
                    elif child.type in ("lexical_declaration", "variable_declaration"):
                        for declarator in child.children:
                            if declarator.type == "variable_declarator":
                                name_node = declarator.child_by_field_name("name")
                                value_node = declarator.child_by_field_name("value")
                                if name_node and value_node:
                                    var_name = get_text(name_node)
                                    # Check if value is a new expression
                                    if value_node.type == "new_expression":
                                        constructor = value_node.child_by_field_name("constructor")
                                        if constructor:
                                            type_name = get_text(constructor).split('(')[0].strip()
                                            var_types[var_name] = type_name
                                    # Also handle simple assignments where value is an identifier (imported class)
                                    # e.g., const jwtService = JwtService; (but JwtService would be a class reference)
                                    # For now, we only capture new expressions; can be extended.

                    discover_nodes(child, current_uri, current_name)

            discover_nodes(tree.root_node, file_uri, "")

            # --- Pass 2: Logic & Dependency Extraction ---
            unclear_relations, extra_relations = self._extract_logic_relations(
                tree.root_node, file_uri, get_text, name, local_scope, var_types, file_path
            )
            
            relations.extend(extra_relations)
            
            return ParserResult(nodes=nodes, relations=relations, unclear_relations=unclear_relations)

        except Exception as e:
            print(f"Error: {e}")
            # In production, you might want to log and re-raise or return empty result
            return ParserResult(nodes=[], relations=[], unclear_relations=[])

    def _extract_logic_relations(self, root_node, file_uri, get_text, file_name, scope, var_types, file_path):
        stack = [(root_node, file_uri)]
        realname_import = {}  # alias -> (real_name, module_dist)
        relation_mapping = []
        relations = []

        while stack:
            node, context_uri = stack.pop()

            # 1. Inheritance (extends)
            if node.type in ("class_declaration", "class"):
                class_name_node = node.child_by_field_name("name")
                if class_name_node:
                    class_name = get_text(class_name_node)
                    context_uri = scope.get(class_name, context_uri)
                    
                    # Look for extends clause in class body
                    base_name = None
                    for child in node.children:
                        if child.type == "class_heritage":
                            # class_heritage contains the extends clause
                            for heritage_child in child.children:
                                if heritage_child.type == "identifier":
                                    base_name = get_text(heritage_child)
                                    break
                                elif heritage_child.type == "member_expression":
                                    base_name = get_text(heritage_child)
                                    break
                            break
                    
                    if base_name:
                        # Resolve the base_name
                        if base_name in realname_import:
                            real_name, dist = realname_import[base_name]
                            relation_mapping.append(
                                UnClearRelation(src=context_uri, node_name=real_name, dist=dist, type="INHERITS")
                            )
                        elif base_name in scope:
                            relations.append(Relation(src=context_uri, dst=scope.get(base_name), type="INHERITS"))
                        else:
                            # Not imported and not in scope - assume same package
                            package = '.'.join(file_path.split('/')[:-1]).replace('/', '.')
                            relation_mapping.append(
                                UnClearRelation(src=context_uri, node_name=base_name, dist=package, type="INHERITS")
                            )

            # 2. ES6 Imports
            elif node.type == "import_statement":
                source_node = node.child_by_field_name("source")
                module_path = ""
                if source_node:
                    module_path = get_text(source_node).strip("'\"")
                
                # Handle different import styles
                for child in node.children:
                    # import { a, b } from 'module'
                    if child.type == "import_clause":
                        for import_child in child.children:
                            # Default import: import Foo from 'module'
                            if import_child.type == "identifier":
                                name = get_text(import_child)
                                realname_import[name] = (name, module_path)
                            
                            # Named imports: import { Foo, Bar as Baz } from 'module'
                            elif import_child.type == "named_imports":
                                for spec in import_child.children:
                                    if spec.type == "import_specifier":
                                        name_node = spec.child_by_field_name("name")
                                        alias_node = spec.child_by_field_name("alias")
                                        if name_node:
                                            real_name = get_text(name_node)
                                            alias = get_text(alias_node) if alias_node else real_name
                                            realname_import[alias] = (real_name, module_path)
                            
                            # Namespace import: import * as Foo from 'module'
                            elif import_child.type == "namespace_import":
                                for ns_child in import_child.children:
                                    if ns_child.type == "identifier":
                                        name = get_text(ns_child)
                                        realname_import[name] = (name, module_path)

            # 3. CommonJS require
            elif node.type == "variable_declarator":
                name_node = node.child_by_field_name("name")
                value_node = node.child_by_field_name("value")
                
                if name_node and value_node and value_node.type == "call_expression":
                    func_node = value_node.child_by_field_name("function")
                    if func_node and get_text(func_node) == "require":
                        args = value_node.child_by_field_name("arguments")
                        if args:
                            for arg in args.children:
                                if arg.type == "string":
                                    module_path = get_text(arg).strip("'\"")
                                    
                                    # Handle destructuring: const { a, b } = require('module')
                                    if name_node.type == "object_pattern":
                                        for prop in name_node.children:
                                            if prop.type == "shorthand_property_identifier_pattern":
                                                prop_name = get_text(prop)
                                                realname_import[prop_name] = (prop_name, module_path)
                                            elif prop.type == "pair_pattern":
                                                key = prop.child_by_field_name("key")
                                                value = prop.child_by_field_name("value")
                                                if key and value:
                                                    real_name = get_text(key)
                                                    alias = get_text(value)
                                                    realname_import[alias] = (real_name, module_path)
                                    else:
                                        name = get_text(name_node)
                                        realname_import[name] = (name, module_path)

            # 4. Function/Method Calls (enhanced to handle member expressions)
            elif node.type == "call_expression":
                func_node = node.child_by_field_name("function")
                if func_node:
                    # Case 1: Simple identifier (function call)
                    if func_node.type == "identifier":
                        call_name = get_text(func_node)
                        if call_name not in self.BUILTIN_BLACKLIST:
                            if call_name in realname_import:
                                real_name, dist = realname_import[call_name]
                                relation_mapping.append(
                                    UnClearRelation(src=context_uri, node_name=real_name, dist=dist, type="USES")
                                )
                            elif call_name in scope:
                                relations.append(Relation(src=context_uri, dst=scope.get(call_name), type="USES"))
                    
                    # Case 2: Member expression (obj.method())
                    elif func_node.type == "member_expression":
                        obj_node = func_node.child_by_field_name("object")
                        prop_node = func_node.child_by_field_name("property")
                        if obj_node and prop_node:
                            method_name = get_text(prop_node)
                            
                            if method_name not in self.BUILTIN_BLACKLIST:
                                # Try to resolve the object's type
                                # Case A: object is an identifier
                                if obj_node.type == "identifier":
                                    base_obj = get_text(obj_node)
                                    # Check if base_obj is in var_types (variable holding a class instance)
                                    if base_obj in var_types:
                                        type_name = var_types[base_obj]
                                        # Resolve type_name via imports or scope
                                        if type_name in realname_import:
                                            real_name, dist = realname_import[type_name]
                                            relation_mapping.append(
                                                UnClearRelation(src=context_uri, node_name=real_name, dist=dist, type="USES")
                                            )
                                        elif type_name in scope:
                                            relations.append(
                                                Relation(src=context_uri, dst=scope[type_name], type="USES")
                                            )
                                        else:
                                            package = '.'.join(file_path.split('/')[:-1]).replace('/', '.')
                                            relation_mapping.append(
                                                UnClearRelation(src=context_uri, node_name=type_name, dist=package, type="USES")
                                            )
                                    elif base_obj in realname_import:
                                        real_name, dist = realname_import[base_obj]
                                        relation_mapping.append(
                                            UnClearRelation(src=context_uri, node_name=real_name, dist=dist, type="USES")
                                        )
                                    elif base_obj in scope:
                                        relations.append(
                                            Relation(src=context_uri, dst=scope[base_obj], type="USES")
                                        )
                                    else:
                                        # No resolution found – create unclear relation with base_obj
                                        package = '.'.join(file_path.split('/')[:-1]).replace('/', '.')
                                        relation_mapping.append(
                                            UnClearRelation(src=context_uri, node_name=base_obj, dist=package, type="USES")
                                        )
                                
                                # Case B: object is a member expression itself (like this.service)
                                elif obj_node.type == "member_expression":
                                    # For something like this.service, the property is 'service'.
                                    # We need to know if 'service' is a field defined in the current class.
                                    # But we don't have class context here easily. However, we can look at the property
                                    # name and check if it's in var_types (field names are stored there).
                                    # Note: var_types maps variable names to types; for fields, we stored field_name -> type.
                                    # So we can use the property name as key.
                                    inner_obj = obj_node.child_by_field_name("object")
                                    inner_prop = obj_node.child_by_field_name("property")
                                    if inner_obj and inner_prop:
                                        # If inner_obj is 'this', then inner_prop is the field name
                                        if inner_obj.type == "this":
                                            field_name = get_text(inner_prop)
                                            if field_name in var_types:
                                                type_name = var_types[field_name]
                                                # Resolve type_name
                                                if type_name in realname_import:
                                                    real_name, dist = realname_import[type_name]
                                                    relation_mapping.append(
                                                        UnClearRelation(src=context_uri, node_name=real_name, dist=dist, type="USES")
                                                    )
                                                elif type_name in scope:
                                                    relations.append(
                                                        Relation(src=context_uri, dst=scope[type_name], type="USES")
                                                    )
                                                else:
                                                    package = '.'.join(file_path.split('/')[:-1]).replace('/', '.')
                                                    relation_mapping.append(
                                                        UnClearRelation(src=context_uri, node_name=type_name, dist=package, type="USES")
                                                    )
                                            else:
                                                # field not found in var_types, fallback to unclear on field_name
                                                package = '.'.join(file_path.split('/')[:-1]).replace('/', '.')
                                                relation_mapping.append(
                                                    UnClearRelation(src=context_uri, node_name=field_name, dist=package, type="USES")
                                                )
                                        else:
                                            # Other nested member expressions (e.g., config.api) – not handled in depth
                                            # Fallback to using the full object text as base
                                            base_obj = get_text(obj_node)
                                            package = '.'.join(file_path.split('/')[:-1]).replace('/', '.')
                                            relation_mapping.append(
                                                UnClearRelation(src=context_uri, node_name=base_obj, dist=package, type="USES")
                                            )
                                    else:
                                        # Malformed member expression? fallback
                                        base_obj = get_text(obj_node)
                                        package = '.'.join(file_path.split('/')[:-1]).replace('/', '.')
                                        relation_mapping.append(
                                            UnClearRelation(src=context_uri, node_name=base_obj, dist=package, type="USES")
                                        )
                                else:
                                    # Object is something else (e.g., call expression result)
                                    # For now, ignore or create unclear with full text
                                    pass

            # 5. New expressions (new ClassName())
            elif node.type == "new_expression":
                constructor = node.child_by_field_name("constructor")
                if constructor:
                    class_name = get_text(constructor).split('(')[0]
                    
                    if class_name not in self.BUILTIN_BLACKLIST:
                        if class_name in realname_import:
                            real_name, dist = realname_import[class_name]
                            relation_mapping.append(
                                UnClearRelation(src=context_uri, node_name=real_name, dist=dist, type="USES")
                            )
                        elif class_name in scope:
                            relations.append(Relation(src=context_uri, dst=scope.get(class_name), type="USES"))
                        else:
                            package = '.'.join(file_path.split('/')[:-1]).replace('/', '.')
                            relation_mapping.append(
                                UnClearRelation(src=context_uri, node_name=class_name, dist=package, type="USES")
                            )

            # Update context for nested traversal
            child_context = context_uri
            if node.type == "function_declaration":
                f_name_node = node.child_by_field_name("name")
                if f_name_node:
                    f_name = get_text(f_name_node)
                    child_context = scope.get(f_name, context_uri)
            elif node.type == "function":  # function expression
                f_name_node = node.child_by_field_name("name")
                if f_name_node:
                    f_name = get_text(f_name_node)
                    child_context = scope.get(f_name, context_uri)
                else:
                    child_context = context_uri  # anonymous functions keep same context
            elif node.type == "method_definition":
                m_name_node = node.child_by_field_name("name")
                if m_name_node:
                    m_name = get_text(m_name_node)
                    child_context = scope.get(m_name, context_uri)
            elif node.type in ("class_declaration", "class"):
                c_name_node = node.child_by_field_name("name")
                if c_name_node:
                    c_name = get_text(c_name_node)
                    child_context = scope.get(c_name, context_uri)

            for child in reversed(node.children):
                stack.append((child, child_context))
                
        return relation_mapping, relations

    def _check_is_endpoint(self, node, get_text_fn):
        """Check if function is an Express.js or similar framework endpoint handler"""
        parent = node.parent
        
        while parent and parent.type != "program":
            # Check if parent is a call_expression (e.g., app.get(...))
            if parent.type == "call_expression":
                func_node = parent.child_by_field_name("function")
                if func_node and func_node.type == "member_expression":
                    prop_node = func_node.child_by_field_name("property")
                    if prop_node:
                        method_name = get_text_fn(prop_node).lower()
                        if method_name in ['get', 'post', 'put', 'delete', 'patch', 'all', 'use']:
                            return True, method_name
            
            parent = parent.parent
        
        return False, ""