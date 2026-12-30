// Modified 2026-12-14 for tiger-mixed-ime: rebrand display attribute description.
#include "DisplayAttributeInfo.h"

static void _InitDefaultDisplayAttr(TF_DISPLAYATTRIBUTE& attr)
{
    ZeroMemory(&attr, sizeof(attr));
    attr.crText.type = TF_CT_NONE;
    attr.crBk.type = TF_CT_NONE;
    attr.lsStyle = TF_LS_DOT;
    attr.fBoldLine = FALSE;
    attr.crLine.type = TF_CT_NONE;
    attr.bAttr = TF_ATTR_INPUT;
}

// ============================================================================
// CDisplayAttributeInfoInput
// ============================================================================

CDisplayAttributeInfoInput::CDisplayAttributeInfoInput() : _refCount(1)
{
    _InitDefaultDisplayAttr(_displayAttribute);
}

STDAPI CDisplayAttributeInfoInput::QueryInterface(REFIID riid, void** ppvObj)
{
    if (!ppvObj) return E_INVALIDARG;
    *ppvObj = nullptr;
    if (IsEqualIID(riid, IID_IUnknown) || IsEqualIID(riid, IID_ITfDisplayAttributeInfo))
    {
        *ppvObj = static_cast<ITfDisplayAttributeInfo*>(this);
        AddRef();
        return S_OK;
    }
    return E_NOINTERFACE;
}

STDAPI_(ULONG) CDisplayAttributeInfoInput::AddRef() { return InterlockedIncrement(&_refCount); }

STDAPI_(ULONG) CDisplayAttributeInfoInput::Release()
{
    LONG cr = InterlockedDecrement(&_refCount);
    if (cr == 0) delete this;
    return cr;
}

STDAPI CDisplayAttributeInfoInput::GetGUID(GUID* pguid)
{
    if (!pguid) return E_INVALIDARG;
    *pguid = c_guidDisplayAttributeInput;
    return S_OK;
}

STDAPI CDisplayAttributeInfoInput::GetDescription(BSTR* pbstrDesc)
{
    if (!pbstrDesc) return E_INVALIDARG;
    *pbstrDesc = SysAllocString(L"TigerMixedIME Input Attribute");
    return (*pbstrDesc != nullptr) ? S_OK : E_OUTOFMEMORY;
}

STDAPI CDisplayAttributeInfoInput::GetAttributeInfo(TF_DISPLAYATTRIBUTE* pda)
{
    if (!pda) return E_INVALIDARG;
    *pda = _displayAttribute;
    return S_OK;
}

STDAPI CDisplayAttributeInfoInput::SetAttributeInfo(const TF_DISPLAYATTRIBUTE* pda)
{
    if (!pda) return E_INVALIDARG;
    _displayAttribute = *pda;
    return S_OK;
}

STDAPI CDisplayAttributeInfoInput::Reset()
{
    _InitDefaultDisplayAttr(_displayAttribute);
    return S_OK;
}

// ============================================================================
// CEnumDisplayAttributeInfo
// ============================================================================

CEnumDisplayAttributeInfo::CEnumDisplayAttributeInfo() : _refCount(1), _index(0) {}

STDAPI CEnumDisplayAttributeInfo::QueryInterface(REFIID riid, void** ppvObj)
{
    if (!ppvObj) return E_INVALIDARG;
    *ppvObj = nullptr;
    if (IsEqualIID(riid, IID_IUnknown) || IsEqualIID(riid, IID_IEnumTfDisplayAttributeInfo))
    {
        *ppvObj = static_cast<IEnumTfDisplayAttributeInfo*>(this);
        AddRef();
        return S_OK;
    }
    return E_NOINTERFACE;
}

STDAPI_(ULONG) CEnumDisplayAttributeInfo::AddRef() { return InterlockedIncrement(&_refCount); }

STDAPI_(ULONG) CEnumDisplayAttributeInfo::Release()
{
    LONG cr = InterlockedDecrement(&_refCount);
    if (cr == 0) delete this;
    return cr;
}

STDAPI CEnumDisplayAttributeInfo::Clone(IEnumTfDisplayAttributeInfo** ppEnum)
{
    if (!ppEnum) return E_INVALIDARG;
    auto* pClone = new CEnumDisplayAttributeInfo();
    pClone->_index = _index;
    *ppEnum = pClone;
    return S_OK;
}

STDAPI CEnumDisplayAttributeInfo::Next(ULONG ulCount, ITfDisplayAttributeInfo** rgInfo, ULONG* pcFetched)
{
    if (!rgInfo) return E_INVALIDARG;
    ULONG fetched = 0;
    while (fetched < ulCount && _index < 1)
    {
        rgInfo[fetched++] = new CDisplayAttributeInfoInput();
        _index++;
    }
    if (pcFetched) *pcFetched = fetched;
    return (fetched == ulCount) ? S_OK : S_FALSE;
}

STDAPI CEnumDisplayAttributeInfo::Reset()
{
    _index = 0;
    return S_OK;
}

STDAPI CEnumDisplayAttributeInfo::Skip(ULONG ulCount)
{
    if (_index + ulCount > 1)
    {
        _index = 1;
        return S_FALSE;
    }
    _index += ulCount;
    return S_OK;
}
