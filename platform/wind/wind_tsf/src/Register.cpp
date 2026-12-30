#include "Register.h"
#include "DisplayAttributeInfo.h"
#include "Globals.h"
#include "InstallPaths.h"
#include <shlwapi.h>
#include <strsafe.h>
#include <inputscope.h>

#pragma comment(lib, "shlwapi.lib")

DEFINE_GUID(GUID_TFCAT_TIPCAP_IMMERSIVESUPPORT,
    0x13A016DF, 0x560B, 0x46CD, 0x94, 0x7A, 0x4C, 0x3A, 0xF1, 0xE0, 0xE3, 0x5D);
DEFINE_GUID(GUID_TFCAT_TIPCAP_SYSTRAYSUPPORT,
    0x25504FB4, 0x7BAB, 0x4BC1, 0x9C, 0x69, 0xCF, 0x81, 0x89, 0x0F, 0x0E, 0xF5);
DEFINE_GUID(GUID_TFCAT_TIPCAP_UIELEMENTENABLED,
    0x49D2F9CF, 0x1F5E, 0x11D7, 0xA6, 0xD3, 0x00, 0x06, 0x5B, 0x84, 0x43, 0x5C);
DEFINE_GUID(GUID_TFCAT_TIPCAP_SECUREMODE,
    0x49D2F9CE, 0x1F5E, 0x11D7, 0xA6, 0xD3, 0x00, 0x06, 0x5B, 0x84, 0x43, 0x5C);

static const GUID* const kTipCategories[] = {
    &GUID_TFCAT_CATEGORY_OF_TIP,
    &GUID_TFCAT_TIP_KEYBOARD,
    &GUID_TFCAT_TIPCAP_SECUREMODE,
    &GUID_TFCAT_TIPCAP_UIELEMENTENABLED,
    &GUID_TFCAT_TIPCAP_INPUTMODECOMPARTMENT,
    &GUID_TFCAT_TIPCAP_COMLESS,
    &GUID_TFCAT_TIPCAP_WOW16,
    &GUID_TFCAT_TIPCAP_IMMERSIVESUPPORT,
    &GUID_TFCAT_TIPCAP_SYSTRAYSUPPORT,
    &GUID_TFCAT_PROP_AUDIODATA,
    &GUID_TFCAT_PROP_INKDATA,
#ifndef __MINGW32__
    &GUID_TFCAT_PROPSTYLE_CUSTOM,
#endif
    &GUID_TFCAT_PROPSTYLE_STATIC,
#ifndef __MINGW32__
    &GUID_TFCAT_PROPSTYLE_STATICCOMPACT,
#endif
    &GUID_TFCAT_DISPLAYATTRIBUTEPROVIDER,
    &GUID_TFCAT_DISPLAYATTRIBUTEPROPERTY,
};

static HRESULT RegisterCOMServer()
{
    WCHAR szModule[MAX_PATH];
    WCHAR szCLSID[39];
    if (GetModuleFileNameW(g_hInstance, szModule, ARRAYSIZE(szModule)) == 0)
        return E_FAIL;

    StringFromGUID2(c_clsidTextService, szCLSID, ARRAYSIZE(szCLSID));

    WCHAR szKey[256];
    StringCchPrintfW(szKey, ARRAYSIZE(szKey), L"CLSID\\%s", szCLSID);

    HKEY hKey = nullptr;
    if (RegCreateKeyExW(HKEY_CLASSES_ROOT, szKey, 0, nullptr,
                        REG_OPTION_NON_VOLATILE, KEY_WRITE, nullptr, &hKey, nullptr) != ERROR_SUCCESS)
        return E_FAIL;

    RegSetValueExW(hKey, nullptr, 0, REG_SZ, (const BYTE*)TEXTSERVICE_DESC,
                   (lstrlenW(TEXTSERVICE_DESC) + 1) * sizeof(WCHAR));
    RegCloseKey(hKey);

    StringCchPrintfW(szKey, ARRAYSIZE(szKey), L"CLSID\\%s\\InprocServer32", szCLSID);
    if (RegCreateKeyExW(HKEY_CLASSES_ROOT, szKey, 0, nullptr,
                        REG_OPTION_NON_VOLATILE, KEY_WRITE, nullptr, &hKey, nullptr) != ERROR_SUCCESS)
        return E_FAIL;

    RegSetValueExW(hKey, nullptr, 0, REG_SZ, (const BYTE*)szModule,
                   (lstrlenW(szModule) + 1) * sizeof(WCHAR));
    RegSetValueExW(hKey, L"ThreadingModel", 0, REG_SZ, (const BYTE*)L"Apartment",
                   (lstrlenW(L"Apartment") + 1) * sizeof(WCHAR));
    RegCloseKey(hKey);
    return S_OK;
}

static HRESULT UnregisterCOMServer()
{
    WCHAR szCLSID[39];
    WCHAR szKey[256];
    StringFromGUID2(c_clsidTextService, szCLSID, ARRAYSIZE(szCLSID));
    StringCchPrintfW(szKey, ARRAYSIZE(szKey), L"CLSID\\%s", szCLSID);
    SHDeleteKeyW(HKEY_CLASSES_ROOT, szKey);
    return S_OK;
}

// Resolve icon path from install root so x64/x86 WOW64 views share a readable icon path.
static void _ResolveIconFile(const WCHAR* szModule, WCHAR* outPath, DWORD cchOut)
{
    WCHAR baseDir[MAX_PATH];
    if (!WindResolveInstallRoot(baseDir, ARRAYSIZE(baseDir)))
    {
        StringCchCopyW(outPath, cchOut, szModule);
        return;
    }
    const WCHAR* name = wcsrchr(szModule, L'\\');
    name = (name != nullptr) ? name + 1 : szModule;
    if (FAILED(StringCchPrintfW(outPath, cchOut, L"%s\\%s", baseDir, name)))
    {
        StringCchCopyW(outPath, cchOut, szModule);
        return;
    }
    DWORD attr = GetFileAttributesW(outPath);
    if (attr == INVALID_FILE_ATTRIBUTES || (attr & FILE_ATTRIBUTE_DIRECTORY))
        StringCchCopyW(outPath, cchOut, szModule);
}

HRESULT RegisterProfile()
{
    WCHAR szModule[MAX_PATH];
    WCHAR szIcon[MAX_PATH];
    if (GetModuleFileNameW(g_hInstance, szModule, ARRAYSIZE(szModule)) == 0)
        return E_FAIL;

    _ResolveIconFile(szModule, szIcon, ARRAYSIZE(szIcon));

    ITfInputProcessorProfileMgr* pProfileMgr = nullptr;
    HRESULT hr = CoCreateInstance(CLSID_TF_InputProcessorProfiles, nullptr, CLSCTX_INPROC_SERVER,
                                  IID_ITfInputProcessorProfileMgr, (void**)&pProfileMgr);
    if (SUCCEEDED(hr) && pProfileMgr != nullptr)
    {
        hr = pProfileMgr->RegisterProfile(
            c_clsidTextService, TEXTSERVICE_LANGID, c_guidProfile,
            TEXTSERVICE_NAME, (ULONG)wcslen(TEXTSERVICE_NAME),
            szIcon, (ULONG)wcslen(szIcon), TEXTSERVICE_ICON_INDEX,
            NULL, 0, TRUE, 0);
        pProfileMgr->Release();
        return hr;
    }

    ITfInputProcessorProfiles* pProfiles = nullptr;
    hr = CoCreateInstance(CLSID_TF_InputProcessorProfiles, nullptr, CLSCTX_INPROC_SERVER,
                          IID_ITfInputProcessorProfiles, (void**)&pProfiles);
    if (SUCCEEDED(hr))
    {
        hr = pProfiles->Register(c_clsidTextService);
        if (SUCCEEDED(hr))
        {
            hr = pProfiles->AddLanguageProfile(
                c_clsidTextService, TEXTSERVICE_LANGID, c_guidProfile,
                TEXTSERVICE_NAME, (ULONG)wcslen(TEXTSERVICE_NAME),
                szIcon, (ULONG)wcslen(szIcon), TEXTSERVICE_ICON_INDEX);
        }
        pProfiles->Release();
    }
    return hr;
}

HRESULT UnregisterProfile()
{
    ITfInputProcessorProfiles* pProfiles = nullptr;
    HRESULT hr = CoCreateInstance(CLSID_TF_InputProcessorProfiles, nullptr, CLSCTX_INPROC_SERVER,
                                  IID_ITfInputProcessorProfiles, (void**)&pProfiles);
    if (SUCCEEDED(hr))
    {
        hr = pProfiles->Unregister(c_clsidTextService);
        pProfiles->Release();
    }
    return hr;
}

static HRESULT _UpdateCategories(bool reg)
{
    ITfCategoryMgr* pCategoryMgr = nullptr;
    HRESULT hr = CoCreateInstance(CLSID_TF_CategoryMgr, nullptr, CLSCTX_INPROC_SERVER,
                                  IID_ITfCategoryMgr, (void**)&pCategoryMgr);
    if (FAILED(hr))
        return hr;

    for (const GUID* pGuid : kTipCategories)
    {
        if (reg)
            pCategoryMgr->RegisterCategory(c_clsidTextService, *pGuid, c_clsidTextService);
        else
            pCategoryMgr->UnregisterCategory(c_clsidTextService, *pGuid, c_clsidTextService);
    }
    if (reg)
        pCategoryMgr->RegisterCategory(c_clsidTextService, GUID_TFCAT_DISPLAYATTRIBUTEPROVIDER, c_guidDisplayAttributeInput);
    else
        pCategoryMgr->UnregisterCategory(c_clsidTextService, GUID_TFCAT_DISPLAYATTRIBUTEPROVIDER, c_guidDisplayAttributeInput);

    pCategoryMgr->Release();
    return S_OK;
}

HRESULT RegisterCategories()   { return _UpdateCategories(true); }
HRESULT UnregisterCategories() { return _UpdateCategories(false); }

HRESULT RegisterServer()
{
    HRESULT hr = CoInitialize(nullptr);
    if (FAILED(hr)) return hr;

    hr = RegisterCOMServer();
    if (SUCCEEDED(hr)) hr = RegisterProfile();
    if (SUCCEEDED(hr)) hr = RegisterCategories();

    CoUninitialize();
    return hr;
}

HRESULT UnregisterServer()
{
    HRESULT hr = CoInitialize(nullptr);
    if (FAILED(hr)) return hr;

    UnregisterCategories();
    UnregisterProfile();
    UnregisterCOMServer();

    CoUninitialize();
    return S_OK;
}
