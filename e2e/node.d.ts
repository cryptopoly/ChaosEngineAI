/**
 * The few Node names the browser tests use, untyped: `@types/node` is not a dependency of this folder. What the
 * type check is for is Playwright's API and the app code the tests import.
 */
declare module "node:child_process";
declare module "node:fs";
declare module "node:path";
declare module "node:zlib";
declare const process: any;
declare const Buffer: any;
declare type Buffer = any;
declare const __dirname: string;
