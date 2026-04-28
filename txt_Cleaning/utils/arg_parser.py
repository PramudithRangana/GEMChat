import argparse


class ARGParser:
    @staticmethod
    def parse_args(arg_string):
        # Set add_help=True (default) but handle the exit 
        parser = argparse.ArgumentParser(description="Text Cleaner Utility")

        # These are now TRUE by default. Typing the flag sets them to FALSE. 
        parser.add_argument('-a', '--apostrophes', action='store_false', help="Keep smart quotes (default: Replace with ASCII)") 
        parser.add_argument('-u', '--unicode', action='store_false', help="Keep complex unicode (default: Normalize)") 
        parser.add_argument('-s', '--underscores', action='store_false', help="Keep underscores (default: Remove)") 
        parser.add_argument('-n', '--hyphen', action='store_false', help="Keep line-break hyphens (default: Fix/Join)") 
        parser.add_argument('-w', '--whitespace', action='store_false', help="Keep extra whitespace (default: Normalize)") 
        parser.add_argument('-c', '--citation', action='store_false', help="Keep citations (default: Remove [1], [2])") 
        parser.add_argument('-b', '--rm_brac', action='store_false', help="Keep brackets (default: Remove brackets only)")
        parser.add_argument('-g', '--cur_per', action='store_false', help="Include Currency and Percentages")  
        parser.add_argument('-p', '--paginate', action='store_false', help="Remove stray page numbers (default: Remove)")  

        # These remain FALSE by default (only turn on if requested) 
        parser.add_argument('-o', '--ocr', action='store_true') 
        parser.add_argument('-d', '--decoline', action='store_true') 
        parser.add_argument('-r', '--romannum', action='store_true') 
        parser.add_argument('-t', '--numtxt', action='store_true') 
        parser.add_argument('-y', '--yeartxt', action='store_true') 
        parser.add_argument('-l', '--dl_brac', action='store_true')
        
        parser.add_argument('--all', action='store_true', help="Keep plain text only")

        try:
            args, _ = parser.parse_known_args(arg_string)

            if args.all:
                return {key: True for key in [
                    "meta_apostrophes", "meta_unicode", "meta_underscores",
                    "meta_paginate", "meta_hyphen", "meta_whitespace",
                    "meta_ocr", "meta_decoline", "meta_romannum",
                    "meta_citation", "meta_numtxt", "meta_yeartxt",
                    "meta_cur_per", "meta_rm_brac", "meta_dl_brac"
                ]}

            return {
                "meta_apostrophes": args.apostrophes,
                "meta_unicode": args.unicode,
                "meta_underscores": args.underscores,
                "meta_paginate": args.paginate,
                "meta_hyphen": args.hyphen,
                "meta_whitespace": args.whitespace,
                "meta_ocr": args.ocr,
                "meta_decoline": args.decoline,
                "meta_romannum": args.romannum,
                "meta_citation": args.citation,
                "meta_numtxt": args.numtxt,
                "meta_yeartxt": args.yeartxt,
                "meta_cur_per": args.cur_per,
                "meta_rm_brac": args.rm_brac,
                "meta_dl_brac": args.dl_brac
            }
        except:
            return {}
