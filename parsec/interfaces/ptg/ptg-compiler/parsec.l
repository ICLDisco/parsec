%{
/*
 * Copyright (c) 2009-2022 The University of Tennessee and The University
 *                         of Tennessee Research Foundation.  All rights
 *                         reserved.
 */

/* When FLEX_FOUND is set, normal dependency tracking will generate the
 * .l.c in the build directory from the .l in the source directory (this file).
 * In addition, one shall invoke by hand the rule to update the pregen
 * .l.c files, before committing any changes to the .l files, e.g.,
 * `make parsec_pregen_flex_bison`.
 *
 * When FLEX_FOUND is not set, the .l.c version of this file is copied
 * from the pregenerated .l.c file in `contrib/pregen_flex_bison`, and
 * modifying this file will result in a compilation error.
 */

#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <assert.h>
#include <ctype.h>

#include "parsec/parsec_config.h"
#include "jdf.h"

extern char *yyfilename;
extern int current_lineno;

#if 0
#define ECHO {fwrite("[", 1, 1, yyout);fwrite( yytext, yyleng, 1, yyout );fwrite("]", 1, 1, yyout);}
#endif
#define ECHO

static char *extern_code(char *base, int len, int line)
{
     char *res;
     int rp, rlen;

     rlen = len + 16 + strlen(yyfilename);
     res = (char*)calloc(1, rlen);

     rp = 0;
     if( !JDF_COMPILER_GLOBAL_ARGS.noline && line) {
         /**
          * As each extern_code is contiguous we only have to set the #line once.
          */
         rp += snprintf(res + rp, rlen - rp, "#line %d \"%s\"\n", current_lineno, yyfilename);
     }
     memcpy(res + rp, base, len);
     rp += len;
     res[rp] = '\0';
     for(rp = 0; rp < len; rp++) {
         if( base[rp] == '\n' ) {
             current_lineno++;
         }
     }
     return res;
}

#define MAX_STR_CONST  1024

char string_buf[MAX_STR_CONST];
char *string_buf_ptr;

/* The files of the include directives being read, innermost last */
#define MAX_INCLUDE_DEPTH 8
static struct {
    void *buffer;     /* YY_BUFFER_STATE of the including file */
    FILE *file;
    char *filename;
    int   lineno;
} include_stack[MAX_INCLUDE_DEPTH];
static int include_depth = 0;
static int interface_file_announced = 0;

/* The header generated from an interface file: dir/zgemm.jdfi -> zgemm_iface.h */
static char *interface_header_name(const char *path)
{
    const char *base = strrchr(path, '/');
    const char *dot;
    char *header;

    base = (NULL == base) ? path : base + 1;
    dot = strrchr(base, '.');
    if( NULL == dot ) dot = base + strlen(base);
    header = (char*)malloc((dot - base) + strlen("_iface.h") + 1);
    memcpy(header, base, dot - base);
    strcpy(header + (dot - base), "_iface.h");
    return header;
}

/* Open the file of an include directive: next to the including file first,
 * then in the --include-dir directories, in order. */
static FILE *open_included_file(const char *name, char **path)
{
    const char *slash = strrchr(yyfilename, '/');
    jdf_name_list_t *dir;
    FILE *file;

    if( '/' == name[0] ) {
        *path = strdup(name);
        return fopen(name, "r");
    }
    if( NULL != slash ) {
        int len = (int)(slash - yyfilename);
        if( -1 == asprintf(path, "%.*s/%s", len, yyfilename, name) ) return NULL;
    } else {
        *path = strdup(name);
    }
    if( NULL != (file = fopen(*path, "r")) ) return file;
    free(*path);
    for( dir = JDF_COMPILER_GLOBAL_ARGS.include_dirs; NULL != dir; dir = dir->next ) {
        if( -1 == asprintf(path, "%s/%s", dir->name, name) ) return NULL;
        if( NULL != (file = fopen(*path, "r")) ) return file;
        free(*path);
    }
    *path = NULL;
    return NULL;
}

/* The C expression of a value definition, @name = expr, ends with the line:
 * drop a trailing // comment and the trailing white spaces. */
static char *value_expression(const char *text)
{
    const char *end = strstr(text, "//");
    char *expr;

    if( NULL == end ) end = text + strlen(text);
    while( (end > text) && ((' ' == end[-1]) || ('\t' == end[-1])) ) end--;
    expr = (char*)malloc(end - text + 1);
    memcpy(expr, text, end - text);
    expr[end - text] = '\0';
    return expr;
}

#if defined(PARSEC_HAVE_RECENT_LEX)
#define YY_USER_ACTION yylloc->first_line = yylloc->last_line = yylineno; \
    yylloc->first_column = yycolumn; yylloc->last_column = yycolumn + yyleng - 1; \
    yycolumn += yyleng;
#define YYLVAL(field)         yylval->field
#define YY_PUSH_STATE(STATE)  yy_push_state(STATE, yyscanner)
#define YY_POP_STATE()        yy_pop_state(yyscanner)
#else
#define YYLVAL(field)         yylval.field
#define YY_PUSH_STATE(STATE)  yy_push_state(STATE)
#define YY_POP_STATE()        yy_pop_state()
typedef void* yyscan_t;
#endif  /* defined(PARSEC_HAVE_RECENT_LEX) */
#if defined(YYPURE) && YYPURE
#define YY_DECL int yylex(struct yyscan_t *yycontrol)
#else
#define YY_DECL int yylex(void)
#endif
#include "parsec.y.h"
%}
/*%option bison-bridge bison-locations*/
/*%option reentrant*/
%option yylineno
%option stack noyy_top_state
%option nounput noinput noyywrap
/*%option debug*/

WHITE         [\f\t\v ]

%x comment
%x properties
%x dstr
%x body
%x body_init
%x value_def
%x value_def_code

%%
                      if( JDF_COMPILER_GLOBAL_ARGS.interface && !interface_file_announced ) {
                          /* the whole input is an interface file */
                          interface_file_announced = 1;
                          return INTERFACE_FILE;
                      }
<INITIAL>^{WHITE}*"#"{WHITE}*include{WHITE}+\"[^\"\n\r]+\" {
                          char *name = strchr(yytext, '"') + 1, *path = NULL;
                          FILE *file;

                          name[strlen(name)-1] = '\0';
                          if( MAX_INCLUDE_DEPTH == include_depth ) {
                              jdf_fatal(current_lineno, "#include \"%s\": too many nested include directives\n", name);
                              exit(1);
                          }
                          if( NULL == (file = open_included_file(name, &path)) ) {
                              jdf_fatal(current_lineno, "#include \"%s\": file not found next to %s or in the --include-dir directories\n",
                                        name, yyfilename);
                              exit(1);
                          }
                          include_stack[include_depth].buffer   = YY_CURRENT_BUFFER;
                          include_stack[include_depth].file     = file;
                          include_stack[include_depth].filename = yyfilename;
                          include_stack[include_depth].lineno   = current_lineno;
                          include_depth++;
                          YYLVAL(string) = interface_header_name(path);
                          yyfilename     = path;
                          current_lineno = 1;
                          yy_switch_to_buffer(yy_create_buffer(file, YY_BUF_SIZE));
                          ECHO; return INCLUDE_START;
                      }
<<EOF>>               {
                          if( 0 == include_depth ) {
                              yyterminate();
                          }
                          include_depth--;
                          yy_delete_buffer(YY_CURRENT_BUFFER);
                          fclose(include_stack[include_depth].file);
                          yy_switch_to_buffer((YY_BUFFER_STATE)include_stack[include_depth].buffer);
                          free(yyfilename);
                          yyfilename     = include_stack[include_depth].filename;
                          current_lineno = include_stack[include_depth].lineno;
                          ECHO; return INCLUDE_END;
                      }
<INITIAL>"@"[a-zA-Z_][a-zA-Z0-9_]*{WHITE}*"=" {
                          int len = 1;
                          char *name;
                          while( ('_' == yytext[len]) || isalnum((unsigned char)yytext[len]) ) len++;
                          name = (char*)malloc(len);
                          memcpy(name, yytext + 1, len - 1);
                          name[len - 1] = '\0';
                          YYLVAL(string) = name;
                          YY_PUSH_STATE(value_def);
                          ECHO; return VALUE_NAME;
                      }
<value_def>[^\n\r]+       {
                          int start = 0;
                          while( (' ' == yytext[start]) || ('\t' == yytext[start]) ) start++;
                          YY_POP_STATE();
                          if( (0 == strncmp(yytext + start, "inline_c", 8)) || ('%' == yytext[start]) ) {
                              /* a block of C code, maybe over several lines */
                              yyless(start);
                              YY_PUSH_STATE(value_def_code);
                          } else {
                              YYLVAL(string) = value_expression(yytext + start);
                              ECHO; return VALUE_EXPR;
                          }
                      }
extern{WHITE}+\"[^\"]+\"{WHITE}+\%\{{WHITE}*[\r\n]+([^\%]|(\%[^\}]))*\%\}                          {
                          int lstart, lend, bstart, skip_line = 0;
                          /* This assumes that no extern language rightfully has a "
                           * in its name, which is also an assumption of the lexer anyway */

                          /* find the beginning of the language */
                          for(lstart = 0; yytext[lstart] != '"'; lstart++) /* nothing */;
                          lstart++;

                          /* find the end of the language */
                          for(lend = lstart + 1; yytext[lend] != '"'; lend++) /* nothing */;
                          YYLVAL(code).language = (char*)calloc(lend-lstart+1, 1);
                          memcpy(YYLVAL(code).language, &yytext[lstart], lend-lstart);

                          /* Search for the start of the body */
                          for(bstart = lend + 1; yytext[bstart] != '{'; bstart++ ) /* nothing */;
                          bstart++;
                          while( yytext[bstart] != '\n' ) bstart++;
                          bstart++;
                          for( lend = 0; lend <= bstart; lend++ )
                              if( yytext[lend] == '\n' ) skip_line++;
                          current_lineno += skip_line;
                          YYLVAL(code).string = extern_code( yytext + bstart, strlen(yytext)-bstart-2, 1 );
                          ECHO; return EXTERN_DECL;
                      }
<INITIAL,properties,value_def_code>(inline_c)?{WHITE}*\%c?\{([^\%]|(\%[^\}]))+\%\}        {
                          int start;
                          if( value_def_code == YY_START ) YY_POP_STATE();
                          for(start = 0; yytext[start] != '{'; start++) /* nothing */ ;
                          start++;
                          YYLVAL(code).string = extern_code( yytext + start, strlen(yytext)-start-2, 0 );
                          YYLVAL(code).language = strdup("C");
                          ECHO; return EXTERN_DECL;
                      }
SIMCOST               { ECHO; return SIMCOST; }
<INITIAL>INTERFACE    {
                          /* a keyword in an interface file only */
                          if( (0 < include_depth) || JDF_COMPILER_GLOBAL_ARGS.interface ) {
                              ECHO; return INTERFACE;
                          }
                          YYLVAL(string) = strdup(yytext);
                          ECHO; return VAR;
                      }
<*>"/*"               { YY_PUSH_STATE(comment);                            }
<comment>[^*\n\r]*    {  /* Eat up non '*'s */                             }
<comment>"*"+[^*/\n\r]* {  /* Eat '*'s not followed by a '/' */            }
<comment>"*"+"/"      { YY_POP_STATE();  /* Done with the comment BLOCK */ }
<*>{WHITE}+           {  /* Eat multiple white-spaces */                   }
<*>[0-9]+             { YYLVAL(number) = atol(yytext);
                        ECHO; return JDF_INT;                              }
CTL                   { YYLVAL(number) = JDF_FLOW_TYPE_CTL;
                        ECHO; return DEPENDENCY_TYPE;                      }
RW                    { YYLVAL(number) = JDF_FLOW_TYPE_READ | JDF_FLOW_TYPE_WRITE;
                        ECHO; return DEPENDENCY_TYPE;                      }
READ                  { YYLVAL(number) = JDF_FLOW_TYPE_READ;
                        ECHO; return DEPENDENCY_TYPE;                      }
RO                    { YYLVAL(number) = JDF_FLOW_TYPE_READ;
                        ECHO; return DEPENDENCY_TYPE;                      }
WRITE                 { YYLVAL(number) = JDF_FLOW_TYPE_WRITE;
                        ECHO; return DEPENDENCY_TYPE;                      }
WO                    { YYLVAL(number) = JDF_FLOW_TYPE_WRITE;
                        ECHO; return DEPENDENCY_TYPE;                      }
"NEW"                 { ECHO; return DATA_NEW;                             }
"NULL"                { ECHO; return DATA_NULL;                            }
<*>"->"               { YYLVAL(dep_type) = JDF_DEP_FLOW_OUT;
                        ECHO; return ARROW;                                }
<*>"<-"               { YYLVAL(dep_type) = JDF_DEP_FLOW_IN;
                        ECHO; return ARROW;                                }
"\["                  { YYLVAL(property) = NULL;
                        YY_PUSH_STATE(properties);
                        ECHO; return PROPERTIES_ON;                        }
<properties>"\]"      { YY_POP_STATE();
                        ECHO; return PROPERTIES_OFF;                       }
<properties>[oO][nN]  { YYLVAL(number) = 1;
                        ECHO; return JDF_INT;                              }
<properties>[tT][rR][uU][eE] {
                        YYLVAL(number) = 1;
                        ECHO; return JDF_INT;                              }
<properties>[yY][eE][sS] {
                        YYLVAL(number) = 1;
                        ECHO; return JDF_INT;                              }
<properties>[oO][fF][fF] {
                        YYLVAL(number) = 0;
                        ECHO; return JDF_INT;                              }
<properties>[fF][aA][lL][sS][eE] {
                        YYLVAL(number) = 0;
                        ECHO; return JDF_INT;                              }
<properties>[nN][oO] {  YYLVAL(number) = 0;
                        ECHO; return JDF_INT;                              }

<INITIAL>^{WHITE}*(?i:body) {
                           YY_PUSH_STATE(body_init);
                           return BODY_START;                              }
<body_init>{WHITE}*[\[] {
                           YY_PUSH_STATE(properties);
                           return PROPERTIES_ON;                           }
<body_init>{WHITE}*[\n\r] {    current_lineno++;
                           YY_POP_STATE();
                           YY_PUSH_STATE(body);                            }
<body>^{WHITE}*(?i:end) { YY_POP_STATE();
                          YYLVAL(string) = extern_code(yytext, strlen(yytext) - 3, 1);
                          ECHO; return BODY_END;                           }
<body>[^\n\r]*        { yymore();}
<body>{WHITE}*[\n\r]  { yymore();}
<body>"//".*[\n\r]    { yymore(); }
^%(?i:option)         { ECHO; return OPTION;                               }
<*>"("                { ECHO; return OPEN_PAR;                             }
<*>")"                { ECHO; return CLOSE_PAR;                            }
<*>"=="               { ECHO; return EQUAL;                                }
<*>"\!="              { ECHO; return NOTEQUAL;                             }
<*>\&\&?              { ECHO; return AND;                                  }
<*>\|\|?              { ECHO; return OR;                                   }
<*>"^"                { ECHO; return XOR;                                  }
<*>"<"                { ECHO; return LESS;                                 }
<*>"<="               { ECHO; return LEQ;                                  }
<*>">"                { ECHO; return MORE;                                 }
<*>">="               { ECHO; return MEQ;                                  }
<*>"\!"               { ECHO; return NOT;                                  }
<*>"\+"               { ECHO; return PLUS;                                 }
<*>"-"                { ECHO; return MINUS;                                }
<*>"\*"               { ECHO; return TIMES;                                }
<*>"/"                { ECHO; return DIV;                                  }
<*>"%"                { ECHO; return MODULO;                               }
<*>"<<"               { ECHO; return SHL;                                  }
<*>">>"               { ECHO; return SHR;                                  }
<*>".."               { ECHO; return RANGE;                                }
<*>"="                { ECHO; return ASSIGNMENT;                           }
<*>"?"                { ECHO; return QUESTION_MARK;                        }
<*>":"                { ECHO; return COLON;                                }
<*>";"                { ECHO; return SEMICOLON;                            }
<*>","                { ECHO; return COMMA;                                }

<dstr>\"              { /* saw closing quote - all done */
                        YY_POP_STATE();
                        *string_buf_ptr = '\0';
                        /* return string constant token type and
                        * value to parser
                        */
                        YYLVAL(string) = string_buf;
                        ECHO; return STRING;                               }
<*>\"                 { string_buf_ptr = string_buf;
                        YY_PUSH_STATE(dstr);                               }

<dstr>[\n\r]          {
                        /* error - unterminated string constant */
                        printf("Unterminated string constant at line %d\n", current_lineno);
                        exit(-1);                                          }

<dstr>\\[0-7]{1,3}    { /* octal escape sequence */
                        int result;

                        (void) sscanf( yytext + 1, "%o", &result );

                        if ( result > 0xff ) {
                            /* error, constant is out-of-bounds */
                            printf("Constant out-of-bound in octal escape sequence at line %d\n", current_lineno);
                            exit(-1);
                        }
                        *string_buf_ptr++ = (char)result;                  }

<dstr>\\[0-9]+        { /* generate error - bad escape sequence; something
                         * like '\48' or '\0777777'
                         */
                         printf("Bad escape sequence at line %d\n", current_lineno);
                         exit(-1);                                         }

<dstr>\\n             { *string_buf_ptr++ = '\n'; current_lineno++;        }
<dstr>\\t             { *string_buf_ptr++ = '\t';                          }
<dstr>\\r             { *string_buf_ptr++ = '\r';                          }
<dstr>\\b             { *string_buf_ptr++ = '\b';                          }
<dstr>\\f             { *string_buf_ptr++ = '\f';                          }

<dstr>\\(.|\n|\r)     { *string_buf_ptr++ = yytext[1];                     }

<dstr>[^\\\n\r\"]+    {
                        char *yptr = yytext;
                        while ( *yptr )
                            *string_buf_ptr++ = *yptr++;                   }

<*>[\n\r]             { current_lineno++;                                  }
<*>"//".*[\n\r]       { current_lineno++;                                  }
<*>[a-zA-Z_][a-zA-Z0-9_]*(\.[a-zA-Z_][a-zA-Z0-9_]*)* {
                        YYLVAL(string) = strdup(yytext);
                        ECHO; return VAR;                                  }
%%

#include "main.c"

